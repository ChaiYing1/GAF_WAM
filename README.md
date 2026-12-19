# GAF_WAM
GAF-WAM: Geometry-Aligned Features for Direct Geometric Conditioning within the Action Expert in World Action Models

## Setup

Use Linux, Python 3.10, CUDA-capable PyTorch and FFmpeg with TorchCodec
support. Example for CUDA 12.8:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
export GAF_ROOT="$PWD"
export PYTHONPATH="$GAF_ROOT/src:$GAF_ROOT/third_party/vggt:$GAF_ROOT/experiments/robotwin:${PYTHONPATH:-}"
export GAF_CHECKPOINTS="$GAF_ROOT/checkpoints"
export DIFFSYNTH_MODEL_BASE_PATH="$GAF_CHECKPOINTS"
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
```

Initialize the shared ActionDiT backbone once. The benchmark-specific
input/output layers are not part of this initialization.

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/gaf_wam.yaml \
  --output "$GAF_CHECKPOINTS/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt" \
  --device cuda --dtype bfloat16
```

### Data

Use the FastWAM LeRobot-format [RoboTwin](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam)
or [LIBERO](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) data.
For RoboTwin, set `ROBOTWIN_DATA` to the dataset directory containing
`meta/tasks.jsonl`, `data/` and `videos/` (default `./data/robotwin`).
For LIBERO, set `LIBERO_DATA` to the parent of the four
`libero_{spatial,goal,object,10}_no_noops_lerobot` directories
(default `./data/libero`). 

## Training

```bash
BENCH=robotwin   # or libero
python scripts/precompute_text_embeds.py data=$BENCH
torchrun --standalone --nproc-per-node=8 scripts/train.py --config-name projector data=$BENCH
torchrun --standalone --nproc-per-node=8 scripts/train.py data=$BENCH
```

The first stage saves the projector at
`runs/<benchmark>/projector/checkpoints/weights/step_001000.pt`.
The joint stage reads this file by default. If you change the first-stage
duration or path, set both `model.geometry.projector_checkpoint` and
`model.geometry.projector_required_step` for joint training.
Use `batch_size`, `gradient_accumulation_steps`, `num_epochs`, `save_every`
and `eval_every` as Hydra overrides. Effective batch size equals per-rank
batch size times world size times accumulation steps. Set
`resume=/absolute/path/to/checkpoints/state/step_XXXXXX` to resume a full
training state. The default policy keeps the latest state. Use a distinct
`output_dir` for each independent run.


## Closed-loop evaluation

Install the corresponding simulator and its assets separately. Run evaluation
in an environment where the dependencies above and the simulator are importable.
Use a **joint** checkpoint with its matching `dataset_stats.json`. The standalone
projector checkpoint is not needed for evaluation. Both policies default to
10 video and 10 action denoising steps.

### LIBERO

Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and
configure its paths. Run one task from the repository root:

```bash
export MUJOCO_GL=egl
python experiments/libero/eval_libero_single.py \
  ckpt=/absolute/path/to/joint/checkpoints/weights/step_XXXXXX.pt \
  EVALUATION.dataset_stats_path=/absolute/path/to/joint/dataset_stats.json \
  EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 \
  EVALUATION.num_trials=50
```

Repeat for task IDs 0 through 9 in each of `libero_spatial`, `libero_object`,
`libero_goal` and `libero_10`. The evaluator reads the suite's initial states.

### RoboTwin

Use the [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)
evaluation harness. From the simulator repository:

```bash
python script/eval_policy.py \
  --config "$GAF_ROOT/experiments/robotwin/deploy_policy.yml" \
  --overrides --task_name hanging_mug --task_config demo_clean \
  --ckpt_setting /absolute/path/to/joint/checkpoints/weights/step_XXXXXX.pt \
  --dataset_stats_path /absolute/path/to/joint/dataset_stats.json --seed 0
```

Use `demo_randomized` for randomized scenes. Scene selection and success
checks are controlled by the external simulator. These commands do not
replay a private test manifest.


