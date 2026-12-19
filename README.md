# Independent study: completing the professor's requirements

| Requirement | Folder | What's there |
|---|---|---|
| Understand how MT works | [01_MT_Basics](01_MT_Basics/MT_Basics.md) | Simple notes: tokenizer, encoder–decoder, attention, Transformer, BLEU/chrF, why Gondi is hard |
| Build a small MT model | [02_Small_MT_Model](02_Small_MT_Model/README.md) | 7.6M-parameter Transformer, Telugu → English, trained from scratch |
| Learn to create synthetic data | [03_Synthetic_Data](03_Synthetic_Data/README.md) | Dictionary + templates, back-translation, and an experiment measuring both |
| Understand RLHF methods | [04_RLHF_DPO](04_RLHF_DPO/README.md) + [../Material](../Material/README.md) | DPO on our own model; Days 1–4 notes for the theory |
| Study AI safety | [05_AI_Safety](05_AI_Safety/README.md) | Simple notes, automatic safety checks, a checklist |
| Deployment (optional) | [06_Deployment](06_Deployment/README.md) | Gradio web demo; how to host it free |
| Presentation | [07_Presentation](07_Presentation/SLIDES_OUTLINE.md) | 15-slide outline, likely questions, chart script |

## How to run everything

All training runs on Google Colab's free GPU:

1. Upload this whole `Prof_Requirements` folder to **My Drive** in Google Drive.
2. Open [RUN_IN_COLAB.ipynb](RUN_IN_COLAB.ipynb) in Colab, set **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom (about 3–4 hours; results are saved to Drive as you go).

## Status

- All code is written and was tested end to end on a laptop CPU with small data and tiny models (to check it runs, not for real scores).
- The Colab run is done (18 Dec 2026). Its real numbers are in `07_Presentation/SLIDES_OUTLINE.md` and `05_AI_Safety/AI_Safety_Notes.md`.
- Data: Samanantar Telugu–English (AI4Bharat). To switch to Telugu → Gondi, see [02_Small_MT_Model/README.md](02_Small_MT_Model/README.md).
