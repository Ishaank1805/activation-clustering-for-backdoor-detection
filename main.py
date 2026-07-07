"""Entry point that runs the full pipeline: train clean and poisoned models, detect poison, repair, and save all artifacts."""

import os

from src import config, utils
from src.data import build_datasets
from src.model import build_model
from src.train import train_model, evaluate, evaluate_asr
from src.detection import run_activation_clustering
from src.repair import repair
from src import visualize
from src.report import write_results


def _banner(text):
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def main():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    print(f"Using device: {config.DEVICE}")
    if config.SMOKE_TEST:
        print(">>> SMOKE_TEST mode: tiny/fast run, numbers are NOT meaningful. <<<")
    utils.set_seed()

    bundle = build_datasets()

    _banner("Backdoor Attack")

    print("\nTraining clean baseline model...")
    clean_model = train_model(build_model(), bundle.clean_train_loader)
    clean_acc_clean = evaluate(clean_model, bundle.clean_test_loader)
    clean_asr = evaluate_asr(clean_model, bundle.triggered_test_loader)
    print(f"\n  Clean Model clean accuracy: {clean_acc_clean:.2f}%")
    print(f"  Clean Model ASR: {clean_asr:.2f}%")

    print("\nTraining poisoned model...")
    poisoned_model = train_model(build_model(), bundle.poisoned_train_loader)
    poisoned_acc_clean = evaluate(poisoned_model, bundle.clean_test_loader)
    poisoned_asr = evaluate_asr(poisoned_model, bundle.triggered_test_loader)
    print(f"\n  Poisoned Model clean accuracy: {poisoned_acc_clean:.2f}%")
    print(f"  Poisoned Model ASR: {poisoned_asr:.2f}%")

    _banner("Activation Clustering")
    detection = run_activation_clustering(poisoned_model, bundle)

    _banner("Model Repair")
    repair_res = repair(bundle, detection)

    metrics = {
        "clean_acc_clean": clean_acc_clean,
        "clean_asr": clean_asr,
        "poisoned_acc_clean": poisoned_acc_clean,
        "poisoned_asr": poisoned_asr,
        "repaired_acc_clean": repair_res.repaired_acc_clean,
        "repaired_asr": repair_res.repaired_asr,
    }

    out_dir = config.OUTPUT_DIR
    _banner("Generating visualizations")
    visualize.plot_trigger_examples(bundle, out_dir=out_dir)
    visualize.plot_attack_summary(metrics, out_dir=out_dir)
    visualize.plot_clustering(detection, out_dir=out_dir)
    visualize.plot_repair_summary(metrics, out_dir=out_dir)

    write_results(bundle, metrics, detection, repair_res, out_dir=out_dir)

    _banner("SUMMARY")
    print(f"\n{'Model':<18} {'Clean Acc':>10} {'ASR':>10}")
    print("-" * 40)
    print(f"{'Clean Baseline':<18} {clean_acc_clean:>9.2f}% {clean_asr:>9.2f}%")
    print(f"{'Poisoned':<18} {poisoned_acc_clean:>9.2f}% {poisoned_asr:>9.2f}%")
    print(f"{'Repaired':<18} {repair_res.repaired_acc_clean:>9.2f}% "
          f"{repair_res.repaired_asr:>9.2f}%")
    print(f"\nDetection: P {detection.precision:.4f}  "
          f"R {detection.recall:.4f}  F1 {detection.f1:.4f}")

    _banner("DONE")


if __name__ == "__main__":
    main()
