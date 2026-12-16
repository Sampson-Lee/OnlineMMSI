# [TMLR 2026] Towards Online Multi-Modal Social Interaction Understanding

[<u>Xinpeng Li</u>](https://sampson-lee.github.io/), [<u>Shijian Deng</u>](https://scholar.google.com/citations?user=7LBj70IAAAAJ&hl=en), [<u>Bolin Lai</u>](https://bolinlai.github.io/), [<u>Weiguo Pian</u>](https://scholar.google.com/citations?user=K-ObTwoAAAAJ&hl=en), [<u>James Matthew Rehg</u>](https://rehg.org/), [<u>Yapeng Tian</u>](https://www.yapengtian.com/)

[[Paper](https://openreview.net/forum?id=5P7yVfUEuD)] [[Project Page](https://sampson-lee.github.io/online-mmsi-project-page/)] [[Hugging Face Dataset](https://huggingface.co/datasets/Xinpeng-Li/Online_MMSI)]

## Introduction

![Online-MMSI-VLM](onlinemmsi-l.png)

In this paper, we introduce a new problem, Online-MMSI, where the model must perform multimodal social interaction understanding (MMSI) using only historical information. Given a recorded video and a multi-party dialogue, the AI assistant is required to immediately identify the speaker’s referent, which is critical for real-world human-AI interaction. Without access to future conversational context, both humans and models experience substantial performance degradation when moving from offline to online settings.

To tackle the challenges, we propose Online-MMSI-VLM, a novel framework based on multimodal large language models. The core innovations of our approach lie in two components: (1) multi-party conversation forecasting, which predicts upcoming speaker turns and utterances in a coarse-to-fine manner; and (2) socially-aware visual prompting, which highlights salient social cues in each video frame using bounding boxes and body keypoints.

Our model achieves state-of-the-art results on three tasks across two datasets, significantly outperforming the baseline and demonstrating the effectiveness of Online-MMSI-VLM.

## Installation
Clone the repo
```
git clone git@github.com:Sampson-Lee/OnlineMMSI.git
cd OnlineMMSI
```

Create an enviroment:
```
conda create -n online_mmsi python=3.11 -y
conda activate online_mmsi
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y
pip install -r requirements.txt
```
Or
```
conda env create -f environment.yml
```

## Dataset

Download the Online-MMSI annotations and follow the video preparation instructions on [Hugging Face](https://huggingface.co/datasets/Xinpeng-Li/Online_MMSI).

To build the dataset with a different history length, see the [dataset guide](dataset/README.md#2-build-the-dataset).

The [Social-IQ STI annotations (JSONL)](https://huggingface.co/datasets/Xinpeng-Li/Online_MMSI/resolve/main/supplemental/social_iq_sti/test.jsonl?download=true) contain the 125 speaking-target items from the cross-dataset evaluation in Appendix A.5.

## Train & Test

#### Qwen2.5-VL-7B
```
TASK = STI # Select one from ["STI", "PCR", "MPP"]
DATASET = youtube # Select one from ["youtube", ego4d]
CUDA_VISIBLE_DEVICES=0 python qwen.py --dataset_name ${TASK}_${DATASET}_video_text_rect_point --video_folder YOUR_PATH --learning_rate 1e-4
```

#### LLaMA-3.2-V
```
TASK = STI # Select one from ["STI", "PCR", "MPP"]
DATASET = youtube # Select one from ["youtube", ego4d]
CUDA_VISIBLE_DEVICES=0 python llama.py --dataset_name ${TASK}_${DATASET}_image_text_rect_point --video_folder YOUR_PATH --learning_rate 1e-4
```


## Citation
If the project is helpful for you, consider citing it.
```
@article{li2025towards,
  title={Towards online multi-modal social interaction understanding},
  author={Li, Xinpeng and Deng, Shijian and Lai, Bolin and Pian, Weiguo and Rehg, James M and Tian, Yapeng},
  journal={Transactions on Machine Learning Research (TMLR)},
  year={2026},
}
```
