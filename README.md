# DINO from scratch
<div style="display: flex; gap: 5px;">
<a href="https://arxiv.org/pdf/2104.14294">
<img src="https://img.shields.io/badge/Arxiv-Paper-green" alt="Arxiv Paper" />
</a>
</div>


###
Implementing ["Emerging Properties in Self-Supervised Vision Transformers"](https://arxiv.org/pdf/2104.14294) from scratch.

### Clone and install dependencies
``` 
git clone https://github.com/alessiopiroli/dino_from_scratch
pip install -r requirements.txt 
```

### Train
``` 
python train.py dino/config/dino_config.yaml
```

### Evaluate
```
python visualize.py dino/config/dino_config.yaml
```

### Qualitative results
> Last-layer `[CLS]` attention map visualizations of Pascal VOC test images.

<img width="960" height="422" alt="dino" src="https://github.com/user-attachments/assets/704dd94c-7dab-42c1-a2c5-c82f4aed8e7f" />
