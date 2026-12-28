//! The only module that crosses the driver ABI. All buffers are owned by one
//! queue and the host only touches mapped memory while the queue is idle.
#![allow(unsafe_code)]
use super::Adapter;
use super::pack::Acceleration;
use ash::{Entry, vk};
use std::ffi::CStr;
use std::sync::Arc;
mod cache;
mod ray;

struct Startup {
    last: std::time::Instant,
    enabled: bool,
}
impl Startup {
    fn new() -> Self {
        Self {
            last: std::time::Instant::now(),
            enabled: std::env::var_os("RUST_CYCLES_PROFILE").is_some(),
        }
    }
    fn mark(&mut self, stage: &str) {
        if self.enabled {
            eprintln!(
                "Vulkan {stage} {:.3} ms",
                self.last.elapsed().as_secs_f64() * 1000.
            );
            self.last = std::time::Instant::now();
        }
    }
}

type Result<T> = std::result::Result<T, String>;
fn vkerr(e: vk::Result) -> String {
    format!("Vulkan: {e:?}")
}

struct Instance {
    _entry: Entry,
    api: ash::Instance,
}
impl Instance {
    fn new() -> Result<Self> {
        // SAFETY: ash keeps the loader alive in Entry until after instance destruction.
        unsafe {
            #[cfg(windows)]
            let entry = Entry::load_from(
                std::path::PathBuf::from(
                    std::env::var_os("SystemRoot").ok_or("SystemRoot missing")?,
                )
                .join("System32/vulkan-1.dll"),
            );
            #[cfg(not(windows))]
            let entry = Entry::load();
            let entry = entry.map_err(|e| format!("Vulkan loader unavailable: {e}"))?;
            let version = entry
                .try_enumerate_instance_version()
                .map_err(vkerr)?
                .unwrap_or(vk::API_VERSION_1_0);
            if version < vk::API_VERSION_1_1 {
                return Err("GPU rendering needs Vulkan 1.1".into());
            }
            let app = vk::ApplicationInfo::default()
                .application_name(c"Rust Cycles")
                .api_version(version.min(vk::API_VERSION_1_2));
            let api = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .map_err(vkerr)?;
            Ok(Self { _entry: entry, api })
        }
    }
    fn devices(&self) -> Result<Vec<(Adapter, vk::PhysicalDevice, u32)>> {
        // SAFETY: all physical handles are enumerated by this live instance.
        unsafe {
            let mut list = Vec::new();
            for physical in self.api.enumerate_physical_devices().map_err(vkerr)? {
                let p = self.api.get_physical_device_properties(physical);
                if p.api_version < vk::API_VERSION_1_1
                    || p.device_type == vk::PhysicalDeviceType::CPU
                {
                    continue;
                }
                let Some(family) = self
                    .api
                    .get_physical_device_queue_family_properties(physical)
                    .iter()
                    .position(|q| {
                        q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    })
                else {
                    continue;
                };
                let name = CStr::from_ptr(p.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let ray_query =
                    p.api_version >= vk::API_VERSION_1_2 && ray::supported(&self.api, physical);
                list.push((
                    Adapter {
                        name,
                        discrete: p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                        ray_query,
                    },
                    physical,
                    family as u32,
                ));
            }
            list.sort_by_key(|(a, _, _)| !a.discrete);
            Ok(list)
        }
    }
}
impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: session resources are destroyed first.
        unsafe {
            self.api.destroy_instance(None);
        }
    }
}
pub(super) fn adapters() -> Result<Vec<Adapter>> {
    Ok(Devices::open()?.0.into_iter().map(|p| p.adapter).collect())
}

#[derive(Default)]
struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    cached: bool,
}
pub(super) struct Session {
    pub discrete: bool,
    _instance: Arc<Instance>,
    physical: vk::PhysicalDevice,
    ray_enabled: bool,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    max_bytes: u64,
    buffers: Vec<Buffer>,
    readback: Option<usize>,
    ray: Option<ray::Structures>,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    commands: vk::CommandPool,
    cmd: vk::CommandBuffer,
    pub seed: u32,
}
/// Keep physical device IDs and capabilities tied to the same live instance
/// for scene packing, shader compilation, and queue creation on every worker.
#[derive(Clone)]
pub(super) struct Devices(Vec<Physical>);
#[derive(Clone)]
pub(super) struct Physical {
    instance: Arc<Instance>,
    adapter: Adapter,
    handle: vk::PhysicalDevice,
    family: u32,
}
// A cached device is idle and has no live child resources. Take exclusive
// ownership for each session so two workers never submit to a shared queue.
struct Idle {
    instance: Arc<Instance>,
    physical: vk::PhysicalDevice,
    ray_enabled: bool,
    device: Option<ash::Device>,
}
impl Drop for Idle {
    fn drop(&mut self) {
        if let Some(device) = self.device.take() {
            // SAFETY: this entry owns the idle device and its parent instance.
            unsafe {
                device.destroy_device(None);
            }
        }
    }
}
// Driver calls during thread-local destruction can run under the Windows
// loader lock. Keep idle devices in a bounded process-wide pool instead.
struct Pool {
    devices: Option<Devices>,
    idle: Vec<Idle>,
}
static POOL: std::sync::Mutex<Pool> = std::sync::Mutex::new(Pool {
    devices: None,
    idle: Vec::new(),
});
fn pool() -> std::sync::MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}
pub(super) fn clear() {
    // Serialize teardown with enumeration. A second instance while a
    // renderer still references the old one can race driver unloading.
    let mut p = pool();
    p.idle.clear();
    if let Some(devices) = &p.devices
        && let Some(first) = devices.0.first()
        && Arc::strong_count(&first.instance) > devices.len()
    {
        return;
    }
    p.devices = None;
}
impl Devices {
    pub fn open() -> Result<Self> {
        let mut cache = pool();
        if let Some(found) = cache.devices.clone() {
            return Ok(found);
        }
        let mut profile = Startup::new();
        let instance = Arc::new(Instance::new()?);
        profile.mark("loader and instance");
        let devices = instance.devices()?;
        profile.mark("enumeration");
        let found = Self(
            devices
                .into_iter()
                .map(|(adapter, handle, family)| Physical {
                    instance: instance.clone(),
                    adapter,
                    handle,
                    family,
                })
                .collect(),
        );
        cache.devices = Some(found.clone());
        Ok(found)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn get(&self, index: usize) -> Result<&Physical> {
        self.0.get(index).ok_or_else(|| {
            format!("GPU {index} unavailable. Use --list-devices to see Vulkan GPUs.")
        })
    }
}
impl Physical {
    pub fn info(&self) -> &Adapter {
        &self.adapter
    }
    pub fn ray_query(&self, scene: &crate::Scene, settings: &crate::Settings) -> bool {
        // A single BVH leaf costs less than building acceleration structures.
        // Use compute for these scenes on all adapters. Some NVIDIA ray
        // query pipelines also missed isolated, coplanar triangles here.
        // On integrated drivers, amortize the more expensive first build
        // over either more geometry, more instances or more paths.
        let paths =
            u64::from(settings.width) * u64::from(settings.height) * u64::from(settings.samples);
        let threshold = if paths > 8 * 1024 * 1024 { 1024 } else { 32768 };
        let triangles = scene
            .objects
            .iter()
            .filter_map(|o| o.geometry.mesh.as_ref())
            .map(|m| m.tris.len())
            .sum::<usize>();
        self.adapter.ray_query
            && triangles > 4
            && (self.adapter.discrete || scene.objects.len() > 128 || triangles > threshold)
    }
    pub fn session(
        &self,
        code: &[u32],
        scene: &[u32],
        film_words: usize,
        rt: &Acceleration,
    ) -> Result<Session> {
        Session::create(self, code, scene, film_words, rt)
    }
}
impl Session {
    fn create(
        gpu: &Physical,
        code: &[u32],
        scene: &[u32],
        film_words: usize,
        rt: &Acceleration,
    ) -> Result<Self> {
        let mut profile = Startup::new();
        let (instance, adapter, physical, family) =
            (gpu.instance.clone(), &gpu.adapter, gpu.handle, gpu.family);
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        // SAFETY: family was selected from this physical device and has at least one queue.
        let mut session = unsafe {
            let mut query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
                .buffer_device_address(true);
            let extensions = ray::EXTENSIONS.map(|name| name.as_ptr());
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
            if rt.lookup.is_some() {
                if !adapter.ray_query {
                    return Err("device lacks ray queries".into());
                }
                info = info
                    .enabled_extension_names(&extensions)
                    .push_next(&mut query)
                    .push_next(&mut accel)
                    .push_next(&mut bda);
            }
            let ray_enabled = rt.lookup.is_some();
            let cached = (|| {
                let mut cache = pool();
                let devices = &mut cache.idle;
                let i = devices.iter().position(|v| {
                    v.physical == physical
                        && v.ray_enabled == ray_enabled
                        && Arc::ptr_eq(&v.instance, &instance)
                })?;
                devices.swap_remove(i).device.take()
            })();
            let device = match cached {
                Some(device) => device,
                None => instance
                    .api
                    .create_device(physical, &info, None)
                    .map_err(vkerr)?,
            };
            let limits = instance.api.get_physical_device_properties(physical).limits;
            Self {
                discrete: adapter.discrete,
                queue: device.get_device_queue(family, 0),
                family,
                device,
                max_bytes: limits.max_storage_buffer_range as u64,
                memory: instance.api.get_physical_device_memory_properties(physical),
                _instance: instance,
                physical,
                ray_enabled,
                buffers: vec![Buffer::default(), Buffer::default()],
                readback: None,
                ray: None,
                set_layout: Default::default(),
                pool: Default::default(),
                set: Default::default(),
                pipeline_layout: Default::default(),
                pipeline: Default::default(),
                commands: Default::default(),
                cmd: Default::default(),
                seed: 0,
            }
        };
        profile.mark("device");
        session.allocate(0, scene.len())?;
        session.allocate(1, film_words)?;
        // Reading a whole tile directly over a write-combined PCIe mapping
        // can cost more than tracing it. Prefer DMA into cached host memory.
        // If that optional allocation fails, direct coherent reads still work.
        if !session.buffers[1].cached {
            session.buffers.push(Buffer::default());
            if session.allocate(2, film_words).is_ok() {
                session.readback = Some(2);
            }
        }
        session.mapped(0, |words| words.copy_from_slice(scene))?;
        // The render kernel resets its accumulators on the first dispatch,
        // the denoiser uploads its source and baking clears each tile.
        unsafe {
            let d = &session.device;
            session.commands = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(session.family),
                    None,
                )
                .map_err(vkerr)?;
            session.cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(session.commands)
                        .command_buffer_count(1),
                )
                .map_err(vkerr)?[0];
        }
        profile.mark("buffers");
        if rt.lookup.is_some() {
            session.build_tree(rt, physical)?;
        }
        profile.mark("acceleration structures");
        session.pipeline(code)?;
        profile.mark("pipeline");
        Ok(session)
    }
    fn allocate(&mut self, index: usize, words: usize) -> Result<()> {
        let size = words as u64 * 4;
        if size == 0 || size > self.max_bytes {
            return Err(format!(
                "GPU storage buffer requires {size} bytes, device limit is {}",
                self.max_bytes
            ));
        }
        let b = &mut self.buffers[index];
        b.size = size;
        // SAFETY: the allocation satisfies this buffer's size, alignment and memory type bits.
        unsafe {
            b.handle = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(match index {
                            1 => {
                                vk::BufferUsageFlags::STORAGE_BUFFER
                                    | vk::BufferUsageFlags::TRANSFER_SRC
                            }
                            2 => vk::BufferUsageFlags::TRANSFER_DST,
                            _ => vk::BufferUsageFlags::STORAGE_BUFFER,
                        })
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(vkerr)?;
            let req = self.device.get_buffer_memory_requirements(b.handle);
            let mut required =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            if index == 2 {
                required |= vk::MemoryPropertyFlags::HOST_CACHED;
            }
            let kinds = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let mut types: Vec<_> = kinds
                .iter()
                .enumerate()
                .filter(|(i, m)| {
                    req.memory_type_bits & (1 << i) != 0 && m.property_flags.contains(required)
                })
                .collect();
            types.sort_by_key(|(_, m)| {
                !m.property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            });
            for (i, kind) in types {
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(i as u32);
                if let Ok(mem) = self.device.allocate_memory(&alloc, None) {
                    b.memory = mem;
                    b.cached = kind
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_CACHED);
                    return self
                        .device
                        .bind_buffer_memory(b.handle, mem, 0)
                        .map_err(vkerr);
                }
            }
        }
        Err(format!("no coherent GPU memory available for {size} bytes"))
    }
    fn mapped(&mut self, index: usize, f: impl FnOnce(&mut [u32])) -> Result<()> {
        let b = &self.buffers[index];
        // SAFETY: host-coherent memory, offsets aligned to u32, no pending submissions.
        unsafe {
            let ptr = self
                .device
                .map_memory(b.memory, 0, b.size, vk::MemoryMapFlags::empty())
                .map_err(vkerr)?;
            f(std::slice::from_raw_parts_mut(
                ptr.cast(),
                b.size as usize / 4,
            ));
            self.device.unmap_memory(b.memory);
        }
        Ok(())
    }
    fn pipeline(&mut self, code: &[u32]) -> Result<()> {
        let d = &self.device;
        let mut bindings = [0, 1]
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .to_vec();
        let mut pool_sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(2),
        ];
        if self.ray.is_some() {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1),
            );
        }
        // SAFETY: all referenced structures live through the corresponding calls.
        // The private Rust emitter defines exactly these bindings and push constants.
        unsafe {
            self.set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(vkerr)?;
            self.pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(vkerr)?;
            let layouts = [self.set_layout];
            self.set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
                .map_err(vkerr)?[0];
            for (i, b) in self.buffers[..2].iter().enumerate() {
                let info = [vk::DescriptorBufferInfo::default()
                    .buffer(b.handle)
                    .range(b.size)];
                let writes = [vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)];
                d.update_descriptor_sets(&writes, &[]);
            }
            if let Some(rt) = &self.ray {
                let handles = [*rt.handles.last().unwrap()];
                let mut tree = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(&handles);
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .push_next(&mut tree);
                d.update_descriptor_sets(&[write], &[]);
            }
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(20)];
            self.pipeline_layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&push),
                    None,
                )
                .map_err(vkerr)?;
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
                .map_err(vkerr)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .name(c"main")
                .module(module);
            let create = [vk::ComputePipelineCreateInfo::default()
                .layout(self.pipeline_layout)
                .stage(stage)];
            let properties = self
                ._instance
                .api
                .get_physical_device_properties(self.physical);
            let disk = cache::Cache::new(&properties, code);
            let bytes = disk
                .as_ref()
                .and_then(cache::Cache::read)
                .unwrap_or_default();
            let mut cache = d
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(&bytes),
                    None,
                )
                .unwrap_or_default();
            let result = d.create_compute_pipelines(cache, &create, None);
            if std::env::var_os("RUST_CYCLES_PROFILE").is_some() {
                eprintln!("Vulkan pipeline cache input {} bytes", bytes.len());
            }
            let retry = result.is_err() && !bytes.is_empty();
            let result = if retry {
                if let Err((partial, _)) = result {
                    for p in partial {
                        d.destroy_pipeline(p, None);
                    }
                }
                d.destroy_pipeline_cache(cache, None);
                cache = d
                    .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                    .unwrap_or_default();
                d.create_compute_pipelines(cache, &create, None)
            } else {
                result
            };
            if result.is_ok()
                && cache != vk::PipelineCache::null()
                && (bytes.is_empty() || retry)
                && let Some(disk) = disk
                && let Ok(data) = d.get_pipeline_cache_data(cache)
            {
                disk.save(&data);
            }
            d.destroy_pipeline_cache(cache, None);
            d.destroy_shader_module(module, None);
            self.pipeline = result.map_err(|(partial, err)| {
                for p in partial {
                    d.destroy_pipeline(p, None);
                }
                vkerr(err)
            })?[0];
        }
        Ok(())
    }
    fn submit(&mut self, record: impl FnOnce(&Self, vk::CommandBuffer)) -> Result<()> {
        let d = &self.device;
        let cmd = self.cmd;
        // SAFETY: this session owns the queue and waits for completion before
        // the next command pool reset or mapped access.
        unsafe {
            d.reset_command_pool(self.commands, vk::CommandPoolResetFlags::empty())
                .map_err(vkerr)?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(vkerr)?;
            record(self, cmd);
            d.end_command_buffer(cmd).map_err(vkerr)?;
            let commands = [cmd];
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&commands)],
                vk::Fence::null(),
            )
            .map_err(vkerr)?;
            d.queue_wait_idle(self.queue).map_err(vkerr)?;
        }
        Ok(())
    }
    /// Keep each dispatch small on desktop GPUs, but avoid a host round trip
    /// between dependent dispatches. Bound command buffer size even for a
    /// single progressive batch of millions of samples.
    pub fn advance(
        &mut self,
        pixels: std::ops::Range<u32>,
        samples: std::ops::Range<u32>,
        step: u32,
        words: usize,
        read: impl FnOnce(&[u32]),
    ) -> Result<()> {
        let (mut n, target) = (samples.start, samples.end);
        if n >= target || step == 0 {
            return Err("invalid sample interval".into());
        }
        while n < target {
            let reset = n == 0;
            let mut steps = [0; 4];
            let mut used = 0;
            while used < steps.len() && n < target {
                n = (n + step).min(target);
                steps[used] = n;
                used += 1;
            }
            let range = (n == target).then_some(0..words);
            self.dispatch_steps(pixels.start, pixels.end, &steps[..used], reset, range)?;
        }
        self.read(0..words, read)
    }
    pub fn dispatch(
        &mut self,
        count: u32,
        steps: &[u32],
        range: std::ops::Range<usize>,
        read: impl FnOnce(&[u32]),
    ) -> Result<()> {
        self.dispatch_steps(0, count, steps, false, Some(range.clone()))?;
        self.read(range, read)
    }
    fn dispatch_steps(
        &mut self,
        start: u32,
        end: u32,
        steps: &[u32],
        reset: bool,
        range: Option<std::ops::Range<usize>>,
    ) -> Result<()> {
        if range
            .as_ref()
            .is_some_and(|r| r.is_empty() || r.end as u64 > self.buffers[1].size / 4)
        {
            return Err("invalid film readback range".into());
        }
        // SAFETY: each invocation owns a distinct pixel. A barrier makes
        // shader writes available to the next dispatch or readback.
        self.submit(|s, cmd| unsafe {
            let d = &s.device;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, s.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                s.pipeline_layout,
                0,
                &[s.set],
                &[],
            );
            for (i, &samples) in steps.iter().enumerate() {
                let mut push = [0u8; 20];
                for (slot, v) in push.chunks_mut(4).zip([
                    start,
                    end,
                    samples,
                    s.seed,
                    u32::from(reset && i == 0),
                ]) {
                    slot.copy_from_slice(&v.to_ne_bytes());
                }
                d.cmd_push_constants(
                    cmd,
                    s.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                d.cmd_dispatch(cmd, (end - start).div_ceil(64), 1, 1);
                // Intermediate sample batches only feed another dispatch.
                // Make the last write visible to the actual readback path.
                let mut stages = vk::PipelineStageFlags::COMPUTE_SHADER;
                let mut access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
                if range.is_some() && i + 1 == steps.len() {
                    if s.readback.is_some() {
                        stages |= vk::PipelineStageFlags::TRANSFER;
                        access |= vk::AccessFlags::TRANSFER_READ;
                    } else {
                        stages |= vk::PipelineStageFlags::HOST;
                        access |= vk::AccessFlags::HOST_READ;
                    }
                }
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(access);
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    stages,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
            // Copy after the last shader barrier, in the same submission.
            // The buffers are disjoint, equally sized and the range was checked above.
            if let (Some(index), Some(range)) = (s.readback, range) {
                let src = &s.buffers[1];
                let dst = &s.buffers[index];
                s.device.cmd_copy_buffer(
                    cmd,
                    src.handle,
                    dst.handle,
                    &[vk::BufferCopy::default()
                        .src_offset(range.start as u64 * 4)
                        .dst_offset(range.start as u64 * 4)
                        .size(range.len() as u64 * 4)],
                );
                let host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                s.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[host],
                    &[],
                    &[],
                );
            }
        })
    }
    fn read(&mut self, range: std::ops::Range<usize>, f: impl FnOnce(&[u32])) -> Result<()> {
        self.mapped(self.readback.unwrap_or(1), |words| f(&words[range]))
    }
    pub fn write_film(&mut self, f: impl FnOnce(&mut [u32])) -> Result<()> {
        self.mapped(1, f)
    }
    pub fn upload_film(&mut self, words: &[u32]) -> Result<()> {
        self.mapped(1, |dst| dst[..words.len()].copy_from_slice(words))
    }
    pub fn upload_scene(&mut self, words: &[u32]) -> Result<()> {
        self.mapped(0, |dst| dst.copy_from_slice(words))
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: all handles are private to this owner. Vulkan destroy functions
        // accept null handles, including when construction returned an error.
        unsafe {
            let d = &self.device;
            let idle = d.device_wait_idle().is_ok();
            d.destroy_command_pool(self.commands, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            if let Some(rt) = &self.ray {
                for &handle in rt.handles.iter().rev() {
                    rt.api.destroy_acceleration_structure(handle, None);
                }
            }
            for b in &self.buffers {
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.memory, None);
            }
            let parked = idle
                && self.pipeline != vk::Pipeline::null()
                && (|| {
                    let mut cache = pool();
                    if !cache.devices.as_ref().is_some_and(|d| {
                        d.0.iter()
                            .any(|p| Arc::ptr_eq(&p.instance, &self._instance))
                    }) {
                        return false;
                    }
                    let pool = &mut cache.idle;
                    if pool.len() >= 4
                        || pool.iter().any(|v| {
                            v.physical == self.physical
                                && v.ray_enabled == self.ray_enabled
                                && Arc::ptr_eq(&v.instance, &self._instance)
                        })
                    {
                        return false;
                    }
                    pool.push(Idle {
                        instance: self._instance.clone(),
                        physical: self.physical,
                        ray_enabled: self.ray_enabled,
                        device: Some(d.clone()),
                    });
                    true
                })();
            if !parked {
                d.destroy_device(None);
            }
        }
    }
}
