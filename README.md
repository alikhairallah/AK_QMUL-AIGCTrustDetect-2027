# AK_QMUL at AIGCTrustDetect 2027 Shared Task 1

Code for our submission to [Shared Task 1](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1.html) of AIGCTrustDetect at COLING 2027. The task is to label a text as human-written (HWT, 0), LLM-generated (LGT, 1) or human-written then LLM-refined (HLT, 2).

## Method

We fine-tune Gemma-4-31B and Qwen3.8-27B with LoRA on the official training texts and altered copies of them, average their softmax distributions and take the argmax as the prediction. The training recipe builds on our [ArGuard system](https://aclanthology.org/2026.arabicnlp-sharedtasks.43/). The details are in `technical_report.pdf`.

| File | Purpose |
|---|---|
| `make_data.py` | Makes the training and validation data, with the altered copies |
| `aigc_task1.py` | Trains one model, or loads the trained one, and scores the test file |
| `ensemble.py` | Averages the two models and writes `prediction.json` |

## Data

The task data are not included. Download [train.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json) and [testp2.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json) into `data/`, and the fastText model [lid.176.bin](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin) next to `make_data.py`.

## Setup

Python 3.11, gcc and one GPU with 80 GB of memory (we used an A100).

```bash
pip install torch==2.14.1 transformers==5.23.0 peft==0.21.3 flash-linear-attention==0.6.0 accelerate==1.16.0 \
    numpy==2.0.2 pandas==2.2.2 scipy==1.13.1 scikit-learn==1.6.1 "python-dateutil<3" \
    rapidfuzz==3.13.0 fasttext-wheel==0.9.2
```

## Reproduce the predictions

Unpack our two trained models from the [release page](https://github.com/alikhairallah/AK_QMUL-AIGCTrustDetect-2027/releases) into `outputs/`, as `outputs/gemma-4-31B_words1/` and `outputs/Qwen3.8-27B_words1/`, then run:

```bash
python make_data.py lid.176.bin
python aigc_task1.py --model google/gemma-4-31B --words 1
python aigc_task1.py --model Qwen/Qwen3.8-27B --words 1
python ensemble.py testp2
```

We used revision `5bbc2fb1` of Gemma-4-31B and `37561816` of Qwen3.8-27B. On another type of GPU a label can change in rare cases (one of 3,000 between an H100 and an A100 in our test).

## Train the models

Without the trained models in `outputs/`, the same commands train them first (on an A100, about 25 hours for Gemma and 19 hours for Qwen). Run a command again to continue a stopped run.

`make_data.py` prints 84,718 training texts, while we trained on the 85,329 in the report. When we made our altered copies, 3,775 paraphrases of official LGT texts were also in the file, so the script made 611 more copies. We removed the paraphrases and their copies before training. This does not affect the predictions of our trained models, but newly trained models can differ from ours.
