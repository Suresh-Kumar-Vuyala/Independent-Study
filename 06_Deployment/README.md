# Step 6: Deployment (web demo)

A small web page: type Telugu, see the English translation from the base model and, side by side, from the DPO model.

## Run it in Colab or on your laptop

```
pip install gradio
python app.py --ckpt ../02_Small_MT_Model/checkpoints/baseline.pt --ckpt2 ../04_RLHF_DPO/checkpoints/dpo.pt
```

In Colab, add `--share` to get a public link that works for about 72 hours. That's good enough for the presentation.

## Host it permanently on Hugging Face Spaces (free)

1. Create a free account at huggingface.co, then **New → Space**, SDK **Gradio**, hardware **CPU basic**.
2. Upload these files to the Space:
   - `app.py` and `requirements.txt` from this folder
   - `model.py` and `utils.py` from `02_Small_MT_Model`
   - `baseline.pt` (copied from `02_Small_MT_Model/checkpoints/`)
   - `dpo.pt` (copied from `04_RLHF_DPO/checkpoints/`), optional
   - `spm.model` (copied from `02_Small_MT_Model/data/`)
3. In the Space's **Settings → Variables**, add `MT_CKPT = baseline.pt` and, if uploaded, `MT_CKPT2 = dpo.pt`.
4. The Space builds and gives you a permanent link.

The model is about 30 MB, so it runs fine on the free CPU.

## Safety note shown on the page

The demo says clearly that it's a research model and must not be used for medical, legal or other important decisions (see step 5).
