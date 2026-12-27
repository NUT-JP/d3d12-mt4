use core::ffi::c_char;
use mt4_sys::*;

#[test]
fn ffi_device_supports_metal4() {
    unsafe {
        let dev = mt4_create_system_default_device();
        assert!(!dev.is_null(), "MTLCreateSystemDefaultDevice returned null");
        assert!(
            mt4_device_supports_metal4(dev),
            "Host GPU does not report MTLGPUFamilyMetal4"
        );
        let mut name = [0 as c_char; 128];
        let len = mt4_device_name(dev, name.as_mut_ptr(), name.len());
        assert!(len > 0);
        let retained = mt4_retain(dev);
        assert_eq!(retained, dev);
        mt4_release(retained);
        mt4_release(dev);
    }
}
