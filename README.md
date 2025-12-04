# Spoof Fingerprint Generation

A CycleGAN-based project for generating spoof fingerprints.

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd spoof-fin-gen
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Prepare your dataset according to the structure shown below.

### Training

Train the CycleGAN model:

```bash
python train.py --config config.yaml
```

The model will:
- Save checkpoints every 20 epochs in `checkpoints/`
- Save sample images in `samples/`
- Save the final model as `checkpoints/final_model.pth`

### Inference

Generate translated images:

```bash
# Translate between domains
python inference.py \
  --model_path checkpoints/final_model.pth \
  --domainA_path path/to/domainA/images \
  --domainB_path path/to/domainB/images \
  --outputA_path outputs/translated_B \
  --outputB_path outputs/translated_A \
  --batch_size 32
```

## Dataset Structure

```
data
├── 2015
├── foreground_2015
│   ├── CrossMatch
│   │   ├── Test
│   │   │   ├── Live
│   │   │   └── Spoof
│   │   │       ├── Body Double
│   │   │       ├── Ecoflex
│   │   │       ├── Gelatin
│   │   │       ├── OOMOO
│   │   │       └── Playdoh
│   │   └── Train
│   │       ├── Live
│   │       └── Spoof
│   │           ├── Body Double
│   │           ├── Ecoflex
│   │           └── Playdoh
│   ├── DigitalPersona
│   │   ├── Test
│   │   │   ├── Live
│   │   │   └── Spoof
│   │   │       ├── Ecoflex 00-50
│   │   │       ├── Gelatine
│   │   │       ├── Latex
│   │   │       ├── Liquid Ecoflex
│   │   │       ├── RTV
│   │   │       └── WoodGlue
│   │   └── Train
│   │       ├── Live
│   │       └── Spoof
│   │           ├── Ecoflex 00-50
│   │           ├── Gelatine
│   │           ├── Latex
│   │           └── WoodGlue
```