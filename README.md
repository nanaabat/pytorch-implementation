# Intro to Deep Learning with PyTorch — exercise notebooks

Coursework from Udacity's [Intro to Deep Learning with PyTorch](https://www.udacity.com/course/deep-learning-pytorch--ud188) (`ud188`), worked in July 2019 by [nanaabat](https://github.com/nanaabat).

These eight notebooks are the **Introduction to PyTorch** lesson: tensors, fully connected networks, training on MNIST and Fashion-MNIST, checkpoints, image folders, and transfer learning with DenseNet. The lesson text in the notebooks is Udacity's. Solutions that were already filled in in July 2019 are still that coursework. The optional Part 7 network and the Part 8 training exercise were unfinished then; those cells are completed here. The repository is named `pytorch-implementation`; it is this coursework, updated so every notebook runs on current PyTorch.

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
| [Part 7 — Loading image data](./Part%207%20-%20Loading%20Image%20Data%20%28Exercises%29.ipynb) | `ImageFolder` loaders, augmentation, and a small conv net for cats and dogs. | Solved | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%207%20-%20Loading%20Image%20Data%20%28Exercises%29.ipynb) |
| [Part 8 — Transfer learning](./Part%208%20-%20Transfer%20Learning%20%28Exercises%29.ipynb) | Train a frozen DenseNet-121 classifier on cats and dogs. | Solved | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/pytorch-implementation/blob/master/Part%208%20-%20Transfer%20Learning%20%28Exercises%29.ipynb) |

Outputs saved in the notebooks are from a top-to-bottom run on 3 December 2026. See the numbers below.

### What running them showed

Checked on 3 December 2026 with Python 3.12.3, `torch==2.15.0` (`2.15.0+cu132`), `torchvision==0.29.2`, `numpy==2.5.5`, `matplotlib==3.11.2`, and `pillow==13.0.0`. The machine had no GPU (`torch.cuda.is_available()` was false), so training ran on CPU. Each notebook was executed with Jupyter from the first cell through the last. No code cell raised.

| Notebook | Result |
| --- | --- |
| Parts 1–4 | Part 1's two-layer network evaluates to `tensor([[0.3171]])`, the value the lesson asks for. Part 3's MNIST training loss went from 1.925 to 0.388 over five epochs. Part 4's Fashion-MNIST training loss went from 1.802 to 0.574. |
| Part 5 | About eight minutes. The network without dropout finished at 88.7% validation accuracy. Both dropout runs use Adam at learning rate 0.003 and finished at 87.2%. Learning rate 0.03 was replaced: at 0.03 the same network stays at chance. |
| Part 6 | Two-epoch test accuracy reached 84.3%. The cell that loads the trained weights into a 400-200-100 network prints the size-mismatch error and does not replace the trained model. The checkpoint that loads afterward is the trained 784-512-256-128-10 network. |
| Part 7 | Loaders read the real Udacity cats-and-dogs set (11,250 train and 1,250 test images per class). The optional conv net was trained on 400 images per class (800 images) for 4 epochs and scored 57.2% on 150 images per class (300 images). That is above the 50% chance line for this short run. |
| Part 8 | Transforms use `RandomResizedCrop` and ImageNet normalization. Three CPU batches of DenseNet-121 took 1.136 seconds each. The classifier was then trained on 256 images per class (512 images) for 3 epochs, with features frozen, and scored 96.0% on 100 images per class (200 images). |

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

Download that dataset with:

```bash
python download_cat_dog.py
```

The script fetches [Cat_Dog_data.zip](https://s3.amazonaws.com/content.udacity-data.com/nd089/Cat_Dog_data.zip) (Udacity's public copy, about 554 MB, still available on 3 December 2026) and extracts `Cat_Dog_data/`. The zip and the extracted images are gitignored. Parts 7 and 8 call the same script when the folder is missing. The verified run used the full archive: 11,250 training images and 1,250 test images in each of `cat` and `dog`. The training cells then draw a balanced subset, named in those cells, so a CPU run finishes in about a minute.

`helper.py` and `fc_model.py` sit next to the notebooks. Parts 2–7 import `helper`. Part 6 also imports `fc_model`. Figures the lesson text points at live in [`assets/`](assets). The helpers and those figures come from the Udacity lesson and are covered by the MIT notice in [NOTICE](NOTICE).

### Open in Colab

Each badge opens that notebook from the `master` branch. Colab loads the notebook by itself, so `import helper` fails until the rest of the repository is on the path. Part 1 has no local imports and can run from the badge. For the others, run this in a cell before the imports:

```python
!git clone --depth 1 https://github.com/nanaabat/pytorch-implementation.git
%cd pytorch-implementation
```

Colab's preinstalled PyTorch is separate from `requirements.txt`. These notebooks call `weights=` on torchvision models and `torch.load(..., weights_only=True)`, which current Colab runtimes provide. Parts 7 and 8 call `download_cat_dog.py` when `Cat_Dog_data/` is absent, which pulls about 554 MB into the Colab session.

## What changed for current PyTorch

Edits that keep the 2019 solutions running on PyTorch 2.15 and torchvision 0.29:

- `dataiter.next()` is now `next(dataiter)`. DataLoader iterators no longer implement `.next()`.
- `models.densenet121(pretrained=True)` is now `models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)`. On torchvision 0.29, `pretrained=True` still loads that same checkpoint and emits a deprecation warning. The `weights` argument is the API the warning names.
- `torch.load` is called with `weights_only=True`. That has been the default since PyTorch 2.6. The state dict and the architecture checkpoint (ints, a list of ints, and tensors) both load under that flag.
- `F.sigmoid` in Part 2 is now `torch.sigmoid`. They compute the same function. `F.sigmoid` still exists on PyTorch 2.15 and did not warn during this run; `torch.sigmoid` is the function the earlier deprecation pointed to.
- `helper.py` and `fc_model.py` were not in the repository, and the notebooks import them. They are the Udacity helpers, with `Variable`, `Tensor.data`, `iterator.next()`, and Matplotlib's removed `box-forced` adjustable mode taken out.
- Part 2 had a scratch cell calling `torch.mm` with a missing argument, above the working solution, so a top-to-bottom run stopped there. That cell is now a comment. The solution under it is unchanged.
- Part 5 trained `Network` in a cell that sat above the class definition. The class cell now comes first. Both dropout loops use Adam at learning rate 0.003. The earlier 0.03 step diverges and leaves accuracy at chance, so it is not the value used in the executed notebook.
- Part 6 still demonstrates a bad `load_state_dict` (400-200-100 versus the trained 512-256-128 network). That attempt is bound to `mismatch` and the `RuntimeError` is printed. The following cell saves the trained model.
- Part 7's optional cell defines a three-convolution network and trains it. The old cell did not import `nn` and called `nn.Linear` with one argument.
- Part 8's transform cell used `transforms.ResizedCrop`, which is not a torchvision transform, and was missing commas. It now uses `RandomResizedCrop`, `Resize`, and `CenterCrop`, with ImageNet normalization. The timing loop runs on CPU when CUDA is absent. The last cell trains the DenseNet-121 classifier and prints test accuracy.
- `download_cat_dog.py` fetches the Udacity cats-and-dogs zip.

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

- Keep Udacity's lesson prose. Say in the pull request which exercise cells you changed.
- Do not commit `Cat_Dog_data/`, `Cat_Dog_data.zip`, `checkpoint.pth`, `.ipynb_checkpoints/`, or the MNIST downloads under `~/.pytorch/`.
- Run the notebooks you touch. `requirements.txt` is the stack this repository was executed with; update the pins when you re-run on newer versions.
