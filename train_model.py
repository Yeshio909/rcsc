from openwakeword.train import train_custom_model

train_custom_model(
    positive_data_dir="processed/positive",
    negative_data_dir="processed/negative",
    output_path="kuzuzangpo.onnx",
    wakeword_name="kuzuzangpo"
)
