"""Waveform-content Stage 1 decoder used by the engineering checkpoints."""

import torch
import torch.nn.functional as F
from torch import nn

from stage1.model import Postnet, SpeakerDecoder


class PretrainedContentStage1(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        import torchaudio

        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved.get("teacher_bundle") != "WAV2VEC2_ASR_BASE_960H"
                or tuple(saved.get("teacher_layers", ())) != (3, 9)
                or saved.get("projection_dim") != 64
                or saved.get("sample_rate") != 16000):
            raise ValueError("Unsupported waveform-content Stage 1 checkpoint")
        self.decoder = SpeakerDecoder()
        self.postnet = Postnet(80)
        self.project = nn.Sequential(nn.Linear(1536, 192), nn.GELU(), nn.Linear(192, 64))
        self.load_state_dict(saved["model"])
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.teacher = bundle.get_model()
        self.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def waveform_content(self, waveform):
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            layers, _ = self.teacher.extract_features(waveform.float(), num_layers=9)
            features = [F.layer_norm(layers[index], (768,)) for index in (2, 8)]
            return self.project(torch.cat(features, dim=-1))

    def decode(self, mel, embedding, content):
        frames = mel.shape[1]
        codes = F.interpolate(content.transpose(1, 2), size=frames,
                              mode="linear", align_corners=False).transpose(1, 2)
        conditioned = torch.cat((codes, embedding[:, None].expand(-1, frames, -1)), dim=-1)
        if conditioned.is_cuda and conditioned.requires_grad:
            with torch.backends.cudnn.flags(enabled=False):
                decoded = self.decoder(conditioned, embedding)
        else:
            decoded = self.decoder(conditioned, embedding)
        return decoded + self.postnet(decoded.transpose(1, 2).contiguous()).transpose(1, 2)
