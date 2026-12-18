import numpy as np
import pandas as pd

RESULTS = "results/eval/"


def main():
    data = pd.read_csv(RESULTS + "critic.csv")
    known = pd.read_csv(RESULTS + "results.csv")
    known = known[known.pipeline.isin(["realesrgan", "realesrgan_gfpgan"])]
    lpips = known.pivot_table(index=["image", "damage", "level"], columns="pipeline", values="lpips").reset_index()
    lpips = lpips.rename(columns={"realesrgan": "lpips_plain", "realesrgan_gfpgan": "lpips_faced"})
    data = data.merge(lpips, on=["image", "damage", "level"])

    pick_plain = data.consistency_faced < data.consistency_plain
    identity = np.where(pick_plain, data.realesrgan, data.realesrgan_gfpgan)
    lpips_rule = np.where(pick_plain, data.lpips_plain, data.lpips_faced)

    print(f"rule picks the plain upscale in {pick_plain.mean():.0%} of {len(data)} images\n")
    print("choice          identity  lpips")
    print(f"always GFPGAN   {data.realesrgan_gfpgan.mean():.3f}     {data.lpips_faced.mean():.3f}")
    print(f"never GFPGAN    {data.realesrgan.mean():.3f}     {data.lpips_plain.mean():.3f}")
    print(f"rule            {identity.mean():.3f}     {lpips_rule.mean():.3f}\n")

    gain = identity - data.realesrgan_gfpgan.to_numpy()
    rng = np.random.default_rng(0)
    means = [rng.choice(gain, len(gain)).mean() for _ in range(2000)]
    low, high = np.percentile(means, [2.5, 97.5])
    print(f"identity gain over always GFPGAN: {gain.mean():+.4f}, 95% interval {low:+.4f} to {high:+.4f}")

    print("\nplain picked, by damage:")
    print(data.assign(pick_plain=pick_plain).groupby("damage").pick_plain.mean().round(2).to_string())


if __name__ == "__main__":
    main()
