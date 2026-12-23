# Modified from HGSFusion (https://github.com/garfield-cpp/HGSFusion) for MCED-MFGI.
from .depth_ffn import DepthFFN
from .depth_ffn_mapping import DepthFFN_mapping

__all__ = {
    'DepthFFN': DepthFFN,
    'DepthFFN_mapping': DepthFFN_mapping,
}
