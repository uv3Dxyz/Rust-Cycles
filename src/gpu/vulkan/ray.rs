//! Vulkan ray queries over a BLAS per shared mesh and a TLAS of instances.
//! Spheres and time-dependent geometry stay in the compute traversal.
use super::*;
use ash::khr::{acceleration_structure as accel, deferred_host_operations, ray_query};
pub(super) const EXTENSIONS: [&CStr; 3] =
    [accel::NAME, ray_query::NAME, deferred_host_operations::NAME];

pub(super) fn supported(api: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    // SAFETY: queried extensions and feature structures belong to this device.
    unsafe {
        let Ok(props) = api.enumerate_device_extension_properties(physical) else {
            return false;
        };
        if !EXTENSIONS.iter().all(|name| {
            props
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == *name)
        }) {
            return false;
        }
        let mut a = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut b = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut q = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        api.get_physical_device_features2(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut a)
                .push_next(&mut b)
                .push_next(&mut q),
        );
        a.acceleration_structure != 0 && b.buffer_device_address != 0 && q.ray_query != 0
    }
}
pub(super) struct Structures {
    pub api: accel::Device,
    pub handles: Vec<vk::AccelerationStructureKHR>,
    alignment: u64,
}

impl Session {
    fn address_buffer(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<(vk::Buffer, u64)> {
        self.buffers.push(Buffer {
            size,
            ..Default::default()
        });
        let b = self.buffers.last_mut().unwrap();
        let d = &self.device;
        // SAFETY: each buffer uses its own DEVICE_ADDRESS allocation and remains
        // live through the last use of the associated acceleration structure.
        unsafe {
            b.handle = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                    None,
                )
                .map_err(vkerr)?;
            let req = d.get_buffer_memory_requirements(b.handle);
            let flags = if host {
                vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let index = (0..self.memory.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && self.memory.memory_types[i as usize]
                            .property_flags
                            .contains(flags)
                })
                .ok_or("no compatible memory for ray queries")?;
            let mut addr = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            b.memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index)
                        .push_next(&mut addr),
                    None,
                )
                .map_err(vkerr)?;
            d.bind_buffer_memory(b.handle, b.memory, 0).map_err(vkerr)?;
            let address = d.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(b.handle),
            );
            Ok((b.handle, address))
        }
    }

    fn build_level(&mut self, words: &[u32], top: bool) -> Result<u64> {
        let count = (words.len() / if top { 16 } else { 9 }) as u32;
        let input_index = self.buffers.len();
        let (_, input) = self.address_buffer(
            words.len() as u64 * 4,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;
        self.mapped(self.buffers.len() - 1, |dst| dst.copy_from_slice(words))?;
        let source = vk::DeviceOrHostAddressConstKHR {
            device_address: input,
        };
        let geometry = if top {
            let ins = vk::AccelerationStructureGeometryInstancesDataKHR::default().data(source);
            vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { instances: ins })
        } else {
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(source)
                .vertex_stride(12)
                .max_vertex(count * 3 - 1)
                .index_type(vk::IndexType::NONE_KHR);
            vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                .flags(vk::GeometryFlagsKHR::OPAQUE)
        };
        let geometries = [geometry];
        let ty = if top {
            vk::AccelerationStructureTypeKHR::TOP_LEVEL
        } else {
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
        };
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty)
            .geometries(&geometries)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: the geometry count is one and sizes come from the selected device.
        unsafe {
            self.ray
                .as_ref()
                .unwrap()
                .api
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &build,
                    &[count],
                    &mut sizes,
                );
        }
        let alignment = self.ray.as_ref().unwrap().alignment;
        let (buffer, _) = self.address_buffer(
            sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            false,
        )?;
        let scratch_index = self.buffers.len();
        let (_, scratch) = self.address_buffer(
            sizes.build_scratch_size + alignment,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let rt = self.ray.as_mut().unwrap();
        // SAFETY: scratch is aligned, all addresses refer to buffers owned by
        // the session, and each synchronous build completes before TLAS use.
        unsafe {
            let handle = rt
                .api
                .create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .ty(ty)
                        .buffer(buffer)
                        .size(sizes.acceleration_structure_size),
                    None,
                )
                .map_err(vkerr)?;
            rt.handles.push(handle);
            let build =
                build
                    .dst_acceleration_structure(handle)
                    .scratch_data(vk::DeviceOrHostAddressKHR {
                        device_address: scratch.next_multiple_of(alignment),
                    });
            let range =
                [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
            let d = &self.device;
            d.reset_command_pool(self.commands, vk::CommandPoolResetFlags::empty())
                .map_err(vkerr)?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(vkerr)?;
            rt.api
                .cmd_build_acceleration_structures(self.cmd, &[build], &[&range]);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
            d.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            d.end_command_buffer(self.cmd).map_err(vkerr)?;
            let cmds = [self.cmd];
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                vk::Fence::null(),
            )
            .map_err(vkerr)?;
            d.queue_wait_idle(self.queue).map_err(vkerr)?;
            // The structure owns its backing allocation. The source vertices
            // and aligned scratch memory are only needed while building it.
            for index in [scratch_index, input_index] {
                let transient = self.buffers.swap_remove(index);
                d.destroy_buffer(transient.handle, None);
                d.free_memory(transient.memory, None);
            }
            Ok(rt.api.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(handle),
            ))
        }
    }
    pub(super) fn build_tree(
        &mut self,
        scene: &Acceleration,
        physical: vk::PhysicalDevice,
    ) -> Result<()> {
        let api = accel::Device::new(&self._instance.api, &self.device);
        let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        // SAFETY: physical belongs to the instance and supports the queried extension.
        unsafe {
            self._instance.api.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
            );
        }
        if scene.instances.len() as u64 > props.max_instance_count
            || scene
                .vertices
                .iter()
                .any(|v| v.len() as u64 / 9 > props.max_primitive_count)
        {
            return Err("scene exceeds adapter ray query limits, use --compute-only".into());
        }
        self.ray = Some(Structures {
            api,
            handles: vec![],
            alignment: props.min_acceleration_structure_scratch_offset_alignment as u64,
        });
        let mut addresses = vec![];
        for vertices in &scene.vertices {
            addresses.push(self.build_level(vertices, false)?);
        }
        let mut instances = Vec::with_capacity(scene.instances.len() * 16);
        for (i, &(mesh, m, visible)) in scene.instances.iter().enumerate() {
            // VkAccelerationStructureInstanceKHR uses row-major 3x4 matrices.
            for j in 0..3 {
                instances.extend([m.x[j], m.y[j], m.z[j], m.t[j]].map(f32::to_bits));
            }
            let addr = addresses[mesh];
            let mask = if visible { 3 } else { 2 };
            instances.extend([i as u32 | (mask << 24), 0, addr as u32, (addr >> 32) as u32]);
        }
        self.build_level(&instances, true)?;
        Ok(())
    }
}
