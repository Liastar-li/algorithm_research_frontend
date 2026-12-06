"""Run from the reproduction checkout with its engineering patch applied."""
import argparse
import csv
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path.cwd() / "algorithms/voiceprint_protection"))
import audio_utils
from evaluate import cosine, load_test_items
from infer import Protector
from stage1.model import pad_mel_to_freq


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage1")
    parser.add_argument("stage2")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    p = Protector(device="cpu", with_cloner=False, stage1_checkpoint=args.stage1,
                  stage2_checkpoint=args.stage2)
    assert p.has_stage1 and p.has_stage2
    items = load_test_items("val", 1)
    assert len(items) == len({speaker for _, speaker in items}) == 10
    audio = [audio_utils.load_audio(path, 16000) for path, _ in items]
    refs = [p.embed_in_space(wav, "upstream") for wav in audio]
    chain, swaps = [], []
    for i, (path, speaker) in enumerate(items):
        for alpha in (0, 0.3, 0.8):
            r = p.protect_stage2(audio[i], alpha=alpha, verbose=False)
            h, adv, stolen = (r[key] for key in ("embedding", "embedding_adv", "stolen_embedding"))
            chain.append(dict(sample=path.name, alpha=alpha, h_adv=cosine(h, adv),
                              h_stolen=cosine(h, stolen), adv_stolen=cosine(adv, stolen),
                              sim_prot=cosine(refs[i], p.embed_in_space(r["protected_waveform"], "upstream")),
                              sim_clone=cosine(refs[i], p.embed_in_space(r["clone_protected_waveform"], "upstream"))))
        # Cross both directions within each disjoint adjacent pair.
        j = i ^ 1
        content = p.stage1.waveform_content(torch.from_numpy(audio[i])[None])
        mel, frames = pad_mel_to_freq(audio_utils.model_mel(audio[i]))
        for target in (i, j):
            identity = torch.from_numpy(p._embed_for_stage2(audio[target]))[None]
            decoded = p.stage1.decode(torch.from_numpy(mel)[None], identity, content)
            wav = p.vocoder.mel_to_wav(decoded[0, :frames].cpu().numpy())
            emb = p.embed_in_space(wav, "upstream")
            swaps.append(dict(content=path.name, identity=items[target][0].name,
                              other=items[j][0].name, sim_content=cosine(emb, refs[i]),
                              sim_other=cosine(emb, refs[j])))
    args.output_dir.mkdir(exist_ok=True, parents=True)
    save(args.output_dir / "chain.csv", chain)
    save(args.output_dir / "swaps.csv", swaps)


if __name__ == "__main__":
    main()
