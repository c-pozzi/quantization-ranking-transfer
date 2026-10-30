"""
AIHWKit tile configurations for Track B.

All configs use the pure-PyTorch tiles (TorchInferenceRPUConfig). The C++
InferenceRPUConfig tiles in aihwkit 1.1.0 are binary-incompatible with the
torch version in .venv and fail at construction.

Note: the Torch tiles do not support forward.w_noise (per-MVM weight noise).
Weight noise is modeled through the noise model instead, which is applied when
weights are programmed (model.drift_analog_weights(t) / program_analog_weights()).

Weights are mapped with per-output-channel abs-max scaling
(weight_scaling_omega=1, columnwise): each output channel is normalized to the
full conductance range and the scale is kept as a digital output factor.
"""
from aihwkit.inference import PCMLikeNoiseModel, GlobalDriftCompensation
from aihwkit.simulator.configs import TorchInferenceRPUConfig
from aihwkit.simulator.parameters import IOParameters, MappingParameter
from aihwkit.simulator.parameters.enums import BoundManagementType, NoiseManagementType


def _mapping() -> MappingParameter:
    return MappingParameter(
        max_input_size=512,
        max_output_size=512,
        digital_bias=True,
        weight_scaling_omega=1.0,
        weight_scaling_columnwise=True,
    )


def _no_noise_model() -> PCMLikeNoiseModel:
    return PCMLikeNoiseModel(prog_noise_scale=0.0, read_noise_scale=0.0, drift_scale=0.0)


def bits_to_res(bits: int) -> float:
    """AIHWKit resolution convention: res = 1 / (2**bits - 2)."""
    return 1.0 / (2**bits - 2)


def ideal_config() -> TorchInferenceRPUConfig:
    """Perfect MVM, no device noise. Analog result must equal digital."""
    cfg = TorchInferenceRPUConfig(mapping=_mapping(), noise_model=_no_noise_model())
    cfg.forward.is_perfect = True
    cfg.drift_compensation = None
    return cfg


def pcm_config(prog_noise: bool = True, read_noise: bool = True, drift: bool = True,
               io_noise: bool = True) -> TorchInferenceRPUConfig:
    """PCM preset: PCMLikeNoiseModel (programming/read noise + drift), 7-bit DAC, 9-bit ADC."""
    cfg = TorchInferenceRPUConfig(
        mapping=_mapping(),
        noise_model=PCMLikeNoiseModel(
            prog_noise_scale=1.0 if prog_noise else 0.0,
            read_noise_scale=1.0 if read_noise else 0.0,
            drift_scale=1.0 if drift else 0.0,
        ),
        drift_compensation=GlobalDriftCompensation() if drift else None,
    )
    if io_noise:
        cfg.forward = IOParameters(
            out_noise=0.04,
            inp_res=bits_to_res(7),
            out_res=bits_to_res(9),
            bound_management=BoundManagementType.NONE,
            noise_management=NoiseManagementType.ABS_MAX,
            out_bound=10.0,
        )
    else:
        cfg.forward.is_perfect = True
    return cfg


def charge_domain_config(adc_bits: int = 8, dac_bits: int = 8,
                         weight_noise_scale: float = 0.1, out_noise: float = 0.0) -> TorchInferenceRPUConfig:
    """Charge-domain proxy: no drift, no read noise, configurable ADC/DAC
    resolution. Low static weight error is modeled as PCM programming noise
    scaled by weight_noise_scale (0 = exact weights)."""
    cfg = TorchInferenceRPUConfig(
        mapping=_mapping(),
        noise_model=PCMLikeNoiseModel(prog_noise_scale=weight_noise_scale,
                                      read_noise_scale=0.0, drift_scale=0.0),
        drift_compensation=None,
    )
    cfg.forward = IOParameters(
        out_noise=out_noise,
        inp_res=bits_to_res(dac_bits),
        out_res=bits_to_res(adc_bits),
        bound_management=BoundManagementType.ITERATIVE,
        noise_management=NoiseManagementType.ABS_MAX,
        out_bound=12.0,
    )
    return cfg
