"""Web demo: type Telugu, get English. Built with Gradio.

Run on your computer or in Colab:
  pip install gradio
  python app.py --ckpt ../02_Small_MT_Model/checkpoints/baseline.pt --ckpt2 ../04_RLHF_DPO/checkpoints/dpo.pt
  (in Colab add --share to get a public link)

To host it free on Hugging Face Spaces, see README.md in this folder.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                              # Spaces: model.py/utils.py copied here
sys.path.insert(1, os.path.join(HERE, "..", "02_Small_MT_Model"))     # local: use step 2's code

import gradio as gr  # noqa: E402

from utils import load_checkpoint, load_tokenizer, translate  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=os.environ.get("MT_CKPT", "baseline.pt"), help="main model")
p.add_argument("--ckpt2", default=os.environ.get("MT_CKPT2", ""), help="optional second model to compare, e.g. DPO")
p.add_argument("--spm", default="", help="tokenizer path, if not found automatically")
p.add_argument("--share", action="store_true", help="public link (Colab)")
args = p.parse_args()


def load(path):
    model, ck = load_checkpoint(path, "cpu")
    return model, load_tokenizer(args.spm or ck["spm"])


systems = {"Base model (SFT)": load(args.ckpt)}
if args.ckpt2:
    systems["After DPO"] = load(args.ckpt2)

EXAMPLES = [["నేను బడికి వెళ్తున్నాను."], ["ఈ రోజు వర్షం పడుతోంది."], ["రైతులకు ప్రభుత్వం సహాయం చేయాలి."],
            ["మా ఊరిలో ఒక పెద్ద చెరువు ఉంది."]]


def run(text):
    text = text.strip()
    if not text:
        return [""] * len(systems)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return ["\n".join(translate(m, sp, lines)) for m, sp in systems.values()]


demo = gr.Interface(
    fn=run,
    inputs=gr.Textbox(label="Telugu", lines=3, placeholder="Type a Telugu sentence (one per line)"),
    outputs=[gr.Textbox(label=name, lines=3) for name in systems],
    examples=EXAMPLES,
    title="Small Telugu → English translator",
    description="A ~7.6M-parameter Transformer trained from scratch. Research demo: translations can be wrong; "
                "do not use for medical, legal or other important decisions.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(share=args.share)
