#[cfg(feature = "vulkan")]
pub(crate) mod bake;
#[cfg(feature = "vulkan")]
pub(crate) mod bsdf;
#[cfg(feature = "vulkan")]
pub(crate) mod denoise;
#[cfg(feature = "vulkan")]
pub(crate) mod ir;
#[cfg(feature = "vulkan")]
pub(crate) mod kernel;
#[cfg(feature = "vulkan")]
mod lighting;
#[cfg(feature = "vulkan")]
mod media;
#[cfg(feature = "vulkan")]
pub(crate) mod pack;
#[cfg(feature = "vulkan")]
pub(crate) mod sampling;
#[cfg(feature = "vulkan")]
mod tiles;
#[cfg(feature = "vulkan")]
pub(crate) mod trace;
#[cfg(feature = "vulkan")]
mod vulkan;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    #[default]
    Cpu,
    Gpu(usize),
    AllGpus,
    Auto,
}
#[derive(Clone, Debug)]
pub struct Adapter {
    pub name: String,
    pub discrete: bool,
    pub ray_query: bool,
}
pub fn adapters() -> Result<Vec<Adapter>, String> {
    #[cfg(feature = "vulkan")]
    {
        vulkan::adapters()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Ok(vec![])
    }
}
/// Release idle Vulkan devices. Call after dropping all renderers to also
/// refresh enumeration on next use. Live renderers retain the current instance.
pub fn clear_gpu_cache() {
    #[cfg(feature = "vulkan")]
    vulkan::clear();
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn compute_on_each_adapter() {
        let list = adapters().unwrap();
        assert!(!list.is_empty());
        for (index, adapter) in list.iter().enumerate() {
            println!("Testing GPU {index} {}", adapter.name);
            let k = ir::Kernel::new();
            let id = k.index() + k.param(0);
            k.when(id.lt(k.param(1)), || {
                let base = id * k.u(4);
                let a = k.u(0).vec(0);
                base.store(0, a * id.float());
                base.store(3, k.param(2));
            });
            let mut session = vulkan::Devices::open()
                .unwrap()
                .get(index)
                .unwrap()
                .session(
                    &k.finish(),
                    &[1f32.to_bits(), 2f32.to_bits(), 3f32.to_bits()],
                    4 * 101,
                    &Default::default(),
                )
                .unwrap();
            assert!(session.dispatch(101, &[47], 0..405, |_| {}).is_err());
            session
                .dispatch(101, &[47], 0..404, |words| {
                    for i in 0..101 {
                        assert_eq!(f32::from_bits(words[4 * i + 1]), 2. * i as f32);
                        assert_eq!(words[4 * i + 3], 47);
                    }
                })
                .unwrap();
        }
    }
}
