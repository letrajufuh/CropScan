"""
CropScan — main entry point.

Usage:
  python main.py download              # download PlantVillage dataset via Kaggle
  python main.py train standard        # train standard TF model
  python main.py train optimized       # train optimized model (mixed-precision + XLA)
  python main.py evaluate              # evaluate both models and compare
  python main.py predict <image_path>  # run inference on a single image
  python main.py serve                 # launch Flask web app
"""

import sys, os


def cmd_download():
    from data.download_dataset import download
    download()


def cmd_train(variant: str):
    if variant == "standard":
        from training.train_standard import train
        train()
    elif variant in ("optimized", "opt"):
        from training.train_optimized import train
        train()
    elif variant == "cnn":
        import config, time, tensorflow as tf
        from models.cnn_model import build_custom_cnn
        from utils.data_loader import build_datasets
        from utils.device_setup import setup as device_setup
        device_setup()
        train_ds, val_ds, test_ds, class_names, num_classes = build_datasets()
        model = build_custom_cnn(num_classes)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING),
            metrics=["accuracy"],
        )
        t0 = time.time()
        model.fit(train_ds, validation_data=val_ds, epochs=config.EPOCHS)
        train_time = time.time() - t0
        loss, acc = model.evaluate(test_ds)
        save_path = os.path.join(config.MODELS_DIR, f"{config.MODEL_CNN}.keras")
        model.save(save_path)
        print(f"CNN — Acc: {acc:.4f}  Train: {train_time:.1f}s")
    else:
        print(f"Unknown variant '{variant}'. Use: standard | optimized | cnn")
        sys.exit(1)


def cmd_evaluate():
    from evaluation.compare_performance import full_report
    full_report()


def cmd_fulleval(args: list):
    from evaluation.full_eval import evaluate, plot_metrics_summary
    targets = args if args else [
        "efficientnetv2s_standard",
        "efficientnetv2s_optimized",
        "mobilenetv2_standard",
    ]
    results = [r for name in targets if (r := evaluate(name))]
    if len(results) > 1:
        plot_metrics_summary(results)


def cmd_predict(image_path: str):
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        sys.exit(1)
    from inference.predict import KerasPredictor
    from recommendations.recommender import format_recommendation_text
    pred = KerasPredictor().predict(image_path)
    print(format_recommendation_text(pred["class_name"], pred["confidence"]))
    print(f"\nTop-5 predictions:")
    for cls, prob in pred["top5"]:
        label = cls.split("___")[-1].replace("_", " ")
        print(f"  {label:<40} {prob*100:5.1f}%")


def cmd_serve():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from app.app import app
    print("Starting CropScan server at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)


def cmd_benchmark():
    from training.benchmark import compare
    compare()


COMMANDS = {
    "download":  lambda _: cmd_download(),
    "train":     lambda args: cmd_train(args[0] if args else "standard"),
    "fulleval":  lambda args: cmd_fulleval(args),
    "evaluate":  lambda _: cmd_evaluate(),
    "predict":   lambda args: cmd_predict(args[0] if args else ""),
    "serve":     lambda _: cmd_serve(),
    "benchmark": lambda _: cmd_benchmark(),
}


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in COMMANDS:
        print(__doc__)
        sys.exit(0)


    cmd  = args[0]
    rest = args[1:]
    COMMANDS[cmd](rest)
 