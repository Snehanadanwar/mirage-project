"""Human-readable names of the detector checkpoints (shared by the Gradio app and the web app)."""
NICE = {"tfidf": "TF-IDF + LR", "gltr": "GPT-2 stats + LR", "roberta": "RoBERTa", "fft": "Fourier + LR",
        "cnn": "CNN (scratch)", "resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0",
        "resnet18_aug": "ResNet-18 + deg. aug.", "lfcc": "LFCC + LR", "w2v": "wav2vec 2.0 + LR",
        "w2v_ens": "wav2vec 2.0, 2 heads (room/mic/silence-robust)", "w2v_chan": "wav2vec 2.0 + LR (room/mic-robust)",
        "melcnn": "Mel-CNN", "melcnn_trim": "Mel-CNN + silence trim", "frame": "ResNet-18 frame avg.",
        "temporal": "ResNet-18 + BiGRU", "fft_genimage_SD15": "Fourier + LR (GenImage, SD1.5)",
        "resnet18_genimage_SD15": "ResNet-18 (GenImage, SD1.5)",
        "resnet18_genimage_all": "ResNet-18 (GenImage, 7 generators)",
        "w2v_trim_chan": "wav2vec 2.0 + LR (room/mic-robust, silence-trimmed)",
        "tfidf_mage": "TF-IDF + LR (MAGE, 27 AI models)", "distilroberta_mage": "DistilRoBERTa (MAGE, 27 AI models)"}


def nice(tag):
    return NICE.get(tag, tag)
