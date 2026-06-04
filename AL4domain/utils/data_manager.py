import logging
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from utils.data import iCIFAR10, iCIFAR100,iCaltech101,iImageNet100,esc50, urbansound8k, audioset16k, cityscapes
from webencodings import labels


class DataManager(object):
    def __init__(self, dataset_name, shuffle, seed, args):
        self.args = args
        self.dataset_name = dataset_name
        self._setup_data(dataset_name, shuffle, seed)

    def get_dataset(
            self, source, mode
    ):
        if source == "train":
            data, targets = self._train_data, self._train_targets
        elif source == "test":
            data, targets = self._test_data, self._test_targets
        else:
            raise ValueError("Unknown data source {}.".format(source))

        if mode == "train":
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == "flip":
            trsf = transforms.Compose(
                [
                    *self._test_trsf,
                    transforms.RandomHorizontalFlip(p=1.0),
                    *self._common_trsf,
                ]
            )
        elif mode == "test":
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError("Unknown mode {}.".format(mode))

        return DummyDataset(data, targets, trsf, self.args, self.use_path)

    def _setup_data(self, dataset_name, shuffle, seed):
        idata = _get_idata(dataset_name, self.args)
        idata.download_data()

        # Data
        if self.args["dataset"] == 'esc50' or self.args["dataset"] == 'audioset16k' or self.args["dataset"] == 'urbansound8k':
            self._train_dataset = idata.train_data
            self._train_data, self._train_targets = torch.stack([self._train_dataset[i][0] for i in range(len(self._train_dataset))]),torch.stack([self._train_dataset[i][1] for i in range(len(self._train_dataset))])
            self._test_dataset = idata.test_data
            self._test_data, self._test_targets = torch.stack([self._test_dataset[i][0] for i in range(len(self._test_dataset))]),torch.stack([self._test_dataset[i][1] for i in range(len(self._test_dataset))])

        else:
            self._train_data, self._train_targets = idata.train_data, idata.train_targets
            self._test_data, self._test_targets = idata.test_data, idata.test_targets
        self.use_path = idata.use_path

        # Transforms
        self._train_trsf = idata.train_trsf
        self._test_trsf = idata.test_trsf
        self._common_trsf = idata.common_trsf


class DummyDataset(Dataset):
    def __init__(self, images, labels, trsf, args, use_path=False):
        assert len(images) == len(labels), "Data size error!"
        self.images = images
        self.labels = labels
        self.trsf = trsf
        self.use_path = use_path
        self.args = args
        if self.args["query_strategy"] =="tidal" or self.args["query_strategy"] =="disal":
            self.moving_prob = np.zeros((args["num_train"], args["class_num"]), dtype=np.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if self.use_path:
            image = self.trsf(pil_loader(self.images[idx]))
        else:
            if self.args["dataset"] == 'esc50' or self.args["dataset"] == 'audioset16k' or self.args["dataset"] == 'urbansound8k':
                image = self.trsf(self.images[idx])
            else:
                image = self.trsf(Image.fromarray(self.images[idx]))
        label = self.labels[idx]
        if self.args["query_strategy"] == "tidal" or self.args["query_strategy"] == "disal":
            moving_prob = self.moving_prob[idx]
            return image, label, idx, moving_prob
        else:
            return image, label, idx


def _map_new_class_index(y, order):
    return np.array(list(map(lambda x: order.index(x), y)))


def _get_idata(dataset_name, args=None):
    name = dataset_name.lower()
    if name == "cifar10":
        return iCIFAR10()
    elif name == "cifar100":
        return iCIFAR100()
    elif name == "caltech101":
        return iCaltech101()
    elif name == "cifar100":
        return iImageNet100()
    elif name == "esc50":
        return esc50(args)
    elif name == "urbansound8k":
        return urbansound8k(args)
    elif name == "audioset16k":
        return audioset16k(args)
    elif name == "cityscapes":
        return cityscapes(args)
    else:
        raise NotImplementedError("Unknown dataset {}.".format(dataset_name))


def pil_loader(path):
    """
    Ref:
    https://pytorch.org/docs/stable/_modules/torchvision/datasets/folder.html#ImageFolder
    """
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def accimage_loader(path):
    """
    Ref:
    https://pytorch.org/docs/stable/_modules/torchvision/datasets/folder.html#ImageFolder
    accimage is an accelerated Image loader and preprocessor leveraging Intel IPP.
    accimage is available on conda-forge.
    """
    import accimage

    try:
        return accimage.Image(path)
    except IOError:
        # Potentially a decoding problem, fall back to PIL.Image
        return pil_loader(path)


def default_loader(path):
    """
    Ref:
    https://pytorch.org/docs/stable/_modules/torchvision/datasets/folder.html#ImageFolder
    """
    from torchvision import get_image_backend

    if get_image_backend() == "accimage":
        return accimage_loader(path)
    else:
        return pil_loader(path)
