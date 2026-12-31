use super::*;

#[test]
fn phase_is_p3() {
    assert_eq!(phase(), "P3");
}

#[test]
fn default_build_reports_feature_disabled() {
    #[cfg(not(feature = "cuda"))]
    {
        assert!(matches!(
            CudaDevice::open(0),
            Err(GpuError::FeatureDisabled)
        ));
        assert!(matches!(device_count(), Err(GpuError::FeatureDisabled)));
    }
}
