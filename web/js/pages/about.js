import { store } from "../store.js";
import { MODS, h, icon, sectionHead } from "../ui.js";

// Numbers below are measured results of this project (see the project report, chapter 6).
const RESULTS = [
  ["Text", "TF-IDF + LR on MAGE (27 language models)", "80.8%", "78.3% unseen GPT-4 · 73.7% paraphrased"],
  ["Image", "ResNet-18 on 7 generators (GenImage)", "97.6%", "94.4–99.2% per generator"],
  ["Speech / audio", "wav2vec 2.0, two heads (ASVspoof 2019 LA)", "99.0%", "unseen attacks · 0.6% real speech called AI"],
  ["Video", "Lip-sync check (GRID corpus)", "0.95–0.97", "AUC on an unseen speaker, offset found exactly"],
];

export function render(root) {
  root.append(h("div", { class: "page-head" }, h("h1", {}, "About MIRAGE"),
    h("p", {}, "Multi-modal Identification of Realistic AI-Generated Evidence.")));

  root.append(h("section", { class: "grid g2" },
    h("div", { class: "card pad prose" }, h("div", { class: "card-title", style: { marginBottom: "12px", color: "var(--text)" } }, icon("scan-eye", 17), "What MIRAGE is"),
      h("p", {}, "MIRAGE is an offline tool that checks whether text, images, speech, audio or video were made by generative AI. " + (store.status?.public ? "This online demo runs the same code on a small CPU server." : "It runs entirely on this computer, without a GPU and without sending anything to the internet.")),
      h("p", {}, "Instead of a single percentage, it gives a calibrated probability, a safe ", h("strong", {}, "Not sure"), " answer when the evidence is weak, and the reasons behind each verdict.")),
    h("div", { class: "card pad prose" }, h("div", { class: "card-title", style: { marginBottom: "12px", color: "var(--text)" } }, icon("shield-check", 17), "Why it matters"),
      h("p", {}, "AI tools now write essays, create photos, clone voices and swap faces. They are used for fake news, voice-cloning fraud and academic cheating."),
      h("p", {}, "A wrong answer also does harm: a student can be falsely accused, or true evidence dismissed as fake. That is why MIRAGE limits false accusations and explains itself."))));

  root.append(h("section", { class: "section" }, sectionHead("Supported content", "One detector per content type, all sharing the same decision layer."),
    h("div", { class: "grid g5" }, Object.entries(MODS).map(([m, i]) => h("div", { class: "card step" },
      h("span", { class: "mod-ico", style: { marginBottom: "12px" } }, icon(i.icon, 18)), h("h4", {}, i.title), h("p", {}, i.desc))))));

  const node = (ic, t, s) => h("div", { class: "node" }, h("span", { class: "mod-ico", style: { width: "32px", height: "32px" } }, icon(ic, 16)), h("b", {}, t), h("span", {}, s));
  const arrow = () => h("div", { class: "arrow" }, icon("arrow-right", 18));
  root.append(h("section", { class: "section" }, sectionHead("Analysis pipeline", "The same steps for every content type."),
    h("div", { class: "flow" },
      node("cloud-upload", "Input", "Text, image, speech, audio or video"), arrow(),
      node("cpu", "Detector", "Trained model for that type gives a score"), arrow(),
      node("gauge", "Calibration", "Temperature scaling turns it into an honest probability"), arrow(),
      node("scale", "Conformal decision", "AI-generated, Genuine or Not sure (≈5% false accusations)"), arrow(),
      node("fingerprint", "Forensics", "Trust check, source, where, why, video cross-checks"), arrow(),
      node("file-down", "Report", "Authenticity score and SHA-256 fingerprints"))));

  root.append(h("section", { class: "section" }, sectionHead("Model architecture"), h("div", { class: "grid g2" },
    [["file-text", "Text", "TF-IDF word statistics with logistic regression, trained on MAGE (27 language models, 10 domains) and HC3. Compared against GPT-2 statistics and RoBERTa."],
      ["image", "Image", "ResNet-18 pre-trained on ImageNet and fine-tuned on seven generators (ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM, Wukong) with blur and JPEG augmentation."],
      ["mic", "Speech and audio", "wav2vec 2.0 features with two small heads: one on whole clips with echo, microphone and noise augmentation, one with silence removed. Scores are averaged."],
      ["video", "Video", "Frames go to the image model, the audio track to the speech model. MediaPipe face landmarks and Whisper-tiny check lips vs. voice, same voice and the spoken words."]]
      .map(([ic, t, s]) => h("div", { class: "card pad" }, h("div", { class: "card-title" }, icon(ic, 17), t), h("p", { class: "muted", style: { margin: "8px 0 0", fontSize: "13.5px" } }, s))))));

  root.append(h("section", { class: "section" }, sectionHead("Datasets and evaluation", "Tested on held-out data, unseen generators and attacks, and real recordings."),
    h("div", { class: "card" }, h("div", { class: "table-wrap" }, h("table", { class: "table" },
      h("thead", {}, h("tr", {}, ["Content", "Model and dataset", "AUC", "Generalisation"].map((t) => h("th", {}, t)))),
      h("tbody", {}, RESULTS.map((r) => h("tr", {}, r.map((c, i) => h("td", { class: i === 2 ? "mono" : i ? "muted" : "" }, c))))))))));

  root.append(h("section", { class: "section" }, sectionHead("Limitations and responsible use"), h("div", { class: "card pad prose" },
    h("p", {}, h("strong", {}, "Not proof. "), "A score is evidence. Brand-new AI tools can evade any detector, and genuine content is occasionally flagged. A person should make the final decision."),
    h("p", {}, h("strong", {}, "Known gaps. "), "Text from a mix of modern models is much harder than ChatGPT alone. Face-swap video detection needs the FaceForensics++ dataset (access pending). The lip-sync threshold was set on one speaker. Music and sound effects are not supported."),
    h("p", {}, h("strong", {}, "Short inputs. "), "Texts under 40 words are answered Not sure, because detectors are close to guessing on them."),
    h("p", {}, h("strong", {}, "Privacy. "), store.status?.public ? "In this online demo, uploads are sent to the demo server, analysed, and deleted right after; results are not saved or listed. For sensitive files, run MIRAGE on your own computer." : "Everything runs on this computer. Uploaded files are deleted right after analysis; only the results are kept in History, and you can turn that off."))));
}
