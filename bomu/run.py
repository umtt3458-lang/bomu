"""Run all three layers and write results to the output directory."""
import json
import os
import time

import torch
import torchvision

from . import data, diffusion, thinking, training_free, understanding

MODES = {
    "smoke": dict(epochs=1, steps=200, minutes=5, sample_steps=10),
    "full": dict(epochs=24, steps=60000, minutes=150, sample_steps=50),
    "trainfree": {},
    "ablation": dict(epochs=24, steps=20000, minutes=60, sample_steps=50),
}


def main(mode="smoke", out="."):
    cfg = MODES[mode]
    if not torch.cuda.is_available():
        raise SystemExit("No GPU: check the Kaggle accelerator setting and phone verification.")
    torch.manual_seed(0)
    device = torch.device("cuda")
    os.makedirs(out, exist_ok=True)
    start = time.time()
    results = {"mode": mode, "gpu": torch.cuda.get_device_name(0)}

    def save_results():
        results["seconds"] = round(time.time() - start)
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump(results, f, indent=2)

    x, y, xt, yt = data.load_cifar10("/tmp/cifar", device)

    if mode == "trainfree":
        results["training_free_test_acc"] = training_free.evaluate(x, y, xt, yt)
        save_results()
        print(json.dumps(results, indent=2))
        return

    model, history = understanding.train(x, y, xt, yt, epochs=cfg["epochs"])
    results["understanding_test_acc"] = history[-1]
    torch.save(model.state_dict(), os.path.join(out, "resnet9.pt"))
    save_results()

    train_tokens = thinking.concept_tokens(model, x)
    test_tokens = thinking.concept_tokens(model, xt[:1000])

    # Ablation compares loss weightings with the same seed, steps and time budget.
    variants = {"minsnr": 5.0, "plain": None} if mode == "ablation" else {"minsnr": 5.0}
    for name, gamma in variants.items():
        torch.manual_seed(1)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        unet, done = diffusion.train(x, train_tokens, steps=cfg["steps"],
                                     minutes=cfg["minutes"], gamma=gamma)
        row = {"diffusion_steps": done, "train_seconds": round(time.time() - t0),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        torch.save(unet.state_dict(), os.path.join(out, f"unet_{name}.pt"))

        # Condition on unseen test images, then ask the understanding layer what it sees.
        torch.manual_seed(2)
        images = torch.cat([diffusion.sample(unet, test_tokens[i:i + 200], cfg["sample_steps"])
                            for i in range(0, 1000, 200)])
        row["generated_concept_acc"] = understanding.accuracy(model, images, yt[:1000])
        grid = torch.cat([xt[:10], images[:10]])
        torchvision.utils.save_image((grid + 1) / 2, os.path.join(out, f"samples_{name}.png"),
                                     nrow=10)
        results[name] = row
        save_results()
    print(json.dumps(results, indent=2))
