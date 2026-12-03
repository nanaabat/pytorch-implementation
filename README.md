# Intro to Deep Learning with PyTorch — exercise notebooks

Coursework from Udacity's [Intro to Deep Learning with PyTorch](https://www.udacity.com/course/deep-learning-pytorch--ud188) (`ud188`), worked in July 2019 by [nanaabat](https://github.com/nanaabat).

These eight notebooks are the **Introduction to PyTorch** lesson: tensors, fully connected networks, training on MNIST and Fashion-MNIST, checkpoints, image folders, and transfer learning with DenseNet. The lesson text in the notebooks is Udacity's. Where an exercise is marked solved below, the code in that cell is the July 2019 solution. The repository is named `pytorch-implementation`; it is this coursework, updated so the notebooks run on current PyTorch.

The same lesson was published in [`udacity/deep-learning-v2-pytorch`](https://github.com/udacity/deep-learning-v2-pytorch/tree/master/intro-to-pytorch) (`intro-to-pytorch`). In 2019 that folder's README described it as part of the AI Programming with Python Nanodegree. The nanodegree has been revised since, so these files are the 2019 lesson. The rest of `ud188` (convolutional networks, style transfer, recurrent networks, deployment) is not in this repository.

## Notebooks

| Notebook | What it covers | Status |  |
| --- | --- | --- | --- |
| [Part 1 — Tensors](./Part%201%20-%20Tensors%20in%20PyTorch%20%28Exercises%29.ipynb) | Build a neuron and a two-layer network from tensors, then share memory with NumPy. | Solved | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%201%20-%20Tensors%20in%20PyTorch%20%28Exercises%29.ipynb) |
| [Part 2 — Neural networks](./Part%202%20-%20Neural%20Networks%20in%20PyTorch%20%28Exercises%29.ipynb) | Hand-rolled MNIST forward pass and softmax, then the same network in `nn.Module`. | Solved | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%202%20-%20Neural%20Networks%20in%20PyTorch%20%28Exercises%29.ipynb) |
| [Part 3 — Training](./Part%203%20-%20Training%20Neural%20Networks%20%28Exercises%29.ipynb) | Loss, autograd, and a five-epoch training loop on MNIST. | Solved | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%203%20-%20Training%20Neural%20Networks%20%28Exercises%29.ipynb) |
| [Part 4 — Fashion-MNIST](./Part%204%20-%20Fashion-MNIST%20%28Exercises%29.ipynb) | Define, train, and spot-check a classifier on Fashion-MNIST. | Solved | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%204%20-%20Fashion-MNIST%20%28Exercises%29.ipynb) |
| [Part 5 — Inference and validation](./Part%205%20-%20Inference%20and%20Validation%20%28Exercises%29.ipynb) | Measure validation accuracy, then train again with dropout. | Solved | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%205%20-%20Inference%20and%20Validation%20%28Exercises%29.ipynb) |
| [Part 6 — Saving and loading](./Part%206%20-%20Saving%20and%20Loading%20Models.ipynb) | Train a Fashion-MNIST network and write a checkpoint. No exercise cells. | Lesson | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%206%20-%20Saving%20and%20Loading%20Models.ipynb) |
| [Part 7 — Loading image data](./Part%207%20-%20Loading%20Image%20Data%20%28Exercises%29.ipynb) | `ImageFolder` loaders and augmentation for cats and dogs. The optional network is unfinished. | Partial | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%207%20-%20Loading%20Image%20Data%20%28Exercises%29.ipynb) |
| [Part 8 — Transfer learning](./Part%208%20-%20Transfer%20Learning%20%28Exercises%29.ipynb) | Load DenseNet-121 and swap in a two-class classifier. The training exercise is unfinished. | Exercise | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%208%20-%20Transfer%20Learning%20%28Exercises%29.ipynb) |

Outputs stored in the notebooks are from the original 2019 sessions. This update did not regenerate them.

### What running them showed

Checked on 3 December 2026 with Python 3.12.3, `torch==2.15.0` (`2.15.0+cu132`), `torchvision==0.29.2`, `numpy==2.5.5`, `matplotlib==3.11.2`, and `pillow==13.0.0`. The machine had no GPU (`torch.cuda.is_available()` was false), so training ran on CPU. Every code cell was executed in order. IPython magics (`%matplotlib`, `%config`) were skipped, and figures used Matplotlib's Agg backend. Nothing printed a warning.

| Notebook | Result |
| --- | --- |
| Parts 1–4 | Ran straight through. Part 1's two-layer network evaluates to `tensor([[0.3171]])`, the value the lesson asks for. Part 2's softmax rows sum to 1. Part 3's MNIST training loss went from about 1.88 to 0.38 over five epochs. Part 4's Fashion-MNIST training loss went from about 1.74 to 0.57. |
| Part 5 | Ran straight through, about eight minutes on CPU. The first model reached about 88% validation accuracy after 30 epochs. The dropout run with learning rate `0.003` reached about 87%. The dropout run with learning rate `0.03` stays near chance (10%): that cell runs, and the step size is too large to learn. |
| Part 6 | Training ran (about 84% test accuracy after two epochs) and the checkpoint load ran. One cell is supposed to fail: it loads a 512-256-128 state dict into a 400-200-100 network and raises a size-mismatch `RuntimeError`. That assignment rebinds `model` before the exception, so the checkpoint written by the next cell is the new 400-200-100 network, not the network that was just trained. |
| Part 7 | The loader and augmentation cells ran against a tiny local `Cat_Dog_data` stand-in (four images per class), not the full Udacity zip. The optional classifier raises `NameError: name 'nn' is not defined`. It also contains an unfinished `nn.Linear(4096,)` call. |
| Part 8 | The transform cell raises `SyntaxError` (a missing comma, and `transforms.ResizedCrop`, which is not a torchvision transform). DenseNet-121 then loads with ImageNet-1K weights, and the classifier replacement runs. The timing loop raises `NameError` because `trainloader` was never created. The last cell is still the course TODO and does not train anything. |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open the `.ipynb` files in Jupyter, VS Code, or Colab. `requirements.txt` pins the libraries the notebooks import. It does not pin Jupyter itself.

On Linux, those version numbers currently install PyTorch's CUDA 13 wheel from PyPI. The wheel runs on CPU when no GPU is present. macOS resolves the same version numbers to the macOS wheel.

The first run of Parts 2–6 downloads MNIST and Fashion-MNIST into `~/.pytorch/`.

Parts 7 and 8 expect a `Cat_Dog_data` directory next to the notebooks:

```text
Cat_Dog_data/train/cat/
Cat_Dog_data/train/dog/
Cat_Dog_data/test/cat/
Cat_Dog_data/test/dog/
```

Part 7 links the copy Udacity already laid out that way: [Cat_Dog_data.zip](https://s3.amazonaws.com/content.udacity-data.com/nd089/Cat_Dog_data.zip) (still available on 3 December 2026, about 554 MB). The zip is not part of this repository. Paths in the notebooks used to point at a single home directory from 2019; they now use `Cat_Dog_data`.

`helper.py` and `fc_model.py` sit next to the notebooks. Parts 2–7 import `helper`. Part 6 also imports `fc_model`. Figures the lesson text points at live in [`assets/`](assets). The helpers and those figures come from the Udacity lesson and are covered by the MIT notice in [NOTICE](NOTICE).

### Open in Colab

Each badge opens that notebook from the `master` branch. Colab loads the notebook by itself, so `import helper` fails until the rest of the repository is on the path. Part 1 has no local imports and can run from the badge. For the others, run this in a cell before the imports:

```python
!git clone --depth 1 https://github.com/nanaabat/pytorch-implementation.git
%cd pytorch-implementation
```

Colab's preinstalled PyTorch is separate from `requirements.txt`. These notebooks call `weights=` on torchvision models and `torch.load(..., weights_only=True)`, which current Colab runtimes provide. Parts 7 and 8 still need `Cat_Dog_data` uploaded or downloaded into the Colab session. The Part 8 transform cell and the Part 7 optional network fail for the reasons in the table above, on Colab and locally.

## What changed for current PyTorch

The exercise solutions are the 2019 ones. The edits below are there so those solutions execute on PyTorch 2.15 and torchvision 0.29.

- `dataiter.next()` is now `next(dataiter)`. DataLoader iterators no longer implement `.next()`.
- `models.densenet121(pretrained=True)` is now `models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)`. On torchvision 0.29, `pretrained=True` still loads that same checkpoint and emits a deprecation warning. The `weights` argument is the API the warning names.
- `torch.load` is called with `weights_only=True`. That has been the default since PyTorch 2.6. The state dict and the architecture checkpoint (ints, a list of ints, and tensors) both load under that flag.
- `F.sigmoid` in Part 2 is now `torch.sigmoid`. They compute the same function. `F.sigmoid` still exists on PyTorch 2.15 and did not warn during this run; `torch.sigmoid` is the function the earlier deprecation pointed to.
- `helper.py` and `fc_model.py` were not in the repository, and the notebooks import them. They are the Udacity helpers, with `Variable`, `Tensor.data`, `iterator.next()`, and Matplotlib's removed `box-forced` adjustable mode taken out.
- Part 2 had a scratch cell calling `torch.mm` with a missing argument, above the working solution, so a top-to-bottom run stopped there. That cell is now a comment. The solution under it is unchanged.
- Part 5 trained `Network` in a cell that sat above the class definition. The class cell now comes first. Both dropout loops are the original code, including the `0.03` learning rate that does not converge.

`Tensor.data` is still used where Part 2's lesson text is demonstrating it (`bias.data.fill_`, `weight.data.normal_`). Those calls ran without a warning on PyTorch 2.15.

## Further reading

- [Intro to Deep Learning with PyTorch (`ud188`)](https://www.udacity.com/course/deep-learning-pytorch--ud188) — the course these notebooks come from. Lesson 4, "Introduction to PyTorch", is this set of notebooks.
- [udacity/deep-learning-v2-pytorch, `intro-to-pytorch`](https://github.com/udacity/deep-learning-v2-pytorch/tree/master/intro-to-pytorch) — Udacity's copy of the lesson, MIT licensed (copyright 2018 Udacity). See [NOTICE](NOTICE).
- [Deep Learning with PyTorch: A 60 Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) — PyTorch's own short course, useful beside Parts 1–3.
- [Transfer Learning for Computer Vision Tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — the official follow-on to Part 8.
- [torchvision models and the `weights` argument](https://pytorch.org/vision/stable/models.html) — how pretrained models are loaded now.
- [`torch.load`](https://pytorch.org/docs/stable/generated/torch.load.html) — `weights_only` and what a checkpoint may contain.
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) — the dataset in Parts 4–6.

## Contributing

Issues and pull requests are welcome, particularly when a future PyTorch release breaks a notebook.

- Keep Udacity's lesson prose. Change exercise code when an API no longer runs, and say in the pull request what you changed.
- Parts 7 and 8 still contain unfinished exercise cells. A solution should be offered as a solution, in a new cell or a clearly named notebook, so the unfinished attempt stays visible.
- Do not commit `Cat_Dog_data/`, `checkpoint.pth`, `.ipynb_checkpoints/`, or the MNIST downloads under `~/.pytorch/`.
- Run the notebooks you touch. `requirements.txt` is the stack this repository was executed with; update the pins when you re-run on newer versions.
