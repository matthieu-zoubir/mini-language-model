# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Report the real hardware and libraries, then time one forward/backward of the default model.

python scripts/check_environment.py
"""

import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch missing: pip install -r requirements.txt")
    from common import autocast_config, get_device, hardware_report
    from config import NUM_SPECIAL, MLMConfig, ModelConfig, PathsConfig
    from model.transformer import MaskedLanguageModel, count_parameters

    for lib in ("tokenizers", "numpy", "pandas", "matplotlib", "langid", "psutil"):
        try:
            mod = __import__(lib)
            print(f"  {lib:11} {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(
                f"  {lib:11} not installed"
                + (" (optional)" if lib in ("langid", "psutil", "matplotlib") else " <- REQUIRED")
            )
    print("Colab:", "google.colab" in sys.modules or os.path.exists("/content"))
    try:
        import psutil

        vm = psutil.virtual_memory()
        print(f"RAM: {vm.total / 1e9:.1f} GB total, {vm.available / 1e9:.1f} GB available")
    except ImportError:
        pass
    print(f"Disk free here: {shutil.disk_usage('.').free / 1e9:.1f} GB")

    device = get_device()
    for k, v in hardware_report(device).items():
        print(f"  {k:18} {v}")
    if device.type == "cpu":
        print("  No GPU detected: fine for tests and inference, too slow for full pre-training.")
    amp_enabled, amp_dtype, _ = autocast_config(device, MLMConfig().mixed_precision)
    print(f"Mixed precision chosen: {amp_dtype if amp_enabled else 'off (fp32)'}")

    cfg = ModelConfig()
    model = MaskedLanguageModel(cfg).to(device)
    print(f"Default model: {count_parameters(model):,} parameters")
    ids = torch.randint(NUM_SPECIAL, cfg.vocab_size, (8, cfg.max_seq_len), device=device)
    labels = torch.where(torch.rand(ids.shape, device=device) < 0.15, ids, torch.full_like(ids, -100))
    for _ in range(2):  # first pass = warm-up
        t0 = time.time()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            loss = model(ids, torch.ones_like(ids), labels)["loss"]
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
    print(f"forward+backward 8 x {cfg.max_seq_len} tokens: {dt * 1000:.0f} ms ({8 * cfg.max_seq_len / dt:,.0f} tok/s)")

    tok_path = PathsConfig.tokenizer_file
    if os.path.exists(tok_path):
        from tokenizer.load_tokenizer import load_tokenizer

        tok = load_tokenizer(tok_path)
        print(f"Tokenizer {tok_path}: vocab {tok.vocab_size}, special ids OK")
    else:
        print(f"Tokenizer {tok_path}: not trained yet")


if __name__ == "__main__":
    main()
