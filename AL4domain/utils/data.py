import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels
from torch.utils.data import Dataset
import csv
import json
import random
import csv
import glob
import os
import pickle

import numpy as np
import torch
import torchaudio


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None


class iCIFAR10(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        # transforms.RandomHorizontalFlip(p=0.5),
        # transforms.ColorJitter(brightness=63 / 255),
    ]
    test_trsf = []
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
        ),
    ]

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR10("./data", train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10("./data", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        # transforms.RandomHorizontalFlip(p=0.5),
        # transforms.ColorJitter(brightness=63 / 255),
    ]
    test_trsf = []
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
        ),
    ]

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100("./data", train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100("./data", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )

class iCaltech101(iData):
    use_path = True
    train_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5020, 0.5020, 0.5020], std=[1.0, 1.0, 1.0]),
    ]

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "./data/101_ObjectCategories/"

        ratio = [0.9, 0.1]
        dataset = ImageFolder(train_dir)
        character = [[] for i in range(len(dataset.classes))]
        for x, y in dataset.imgs:  # .samples:    use .imgs for torchvision 0.2.0, and .samples for 0.4.2
            # if y != 0:     # remove the Background class, will incur cuda issue
            character[y].append(x)
        del character[0]  # use this to remove the Background class

        train_inputs, val_inputs, test_inputs = [], [], []
        train_labels, val_labels, test_labels = [], [], []
        for i, data in enumerate(character):
            num_sample_train = int(len(data) * ratio[0])
            num_sample_val = len(data) - num_sample_train
            index = list(range(len(data)))
            random.shuffle(index)
            train_index = index[:num_sample_train]
            val_index = index[num_sample_train:num_sample_train + num_sample_val]
            for x in train_index:
                train_inputs.append(str(data[x]))
                train_labels.append(i)
            for x in val_index:
                val_inputs.append(str(data[x]))
                val_labels.append(i)

        self.train_data, self.train_targets = np.array(train_inputs), np.array(train_labels)
        self.test_data, self.test_targets = np.array(val_inputs),np.array(val_labels)


class iImageNet100(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]


    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "[DATA-PATH]/train/"
        test_dir = "[DATA-PATH]/val/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

def make_index_dict(label_csv):
    index_lookup = {}
    with open(label_csv, 'r') as f:
        csv_reader = csv.DictReader(f)
        line_count = 0
        for row in csv_reader:
            index_lookup[row['mid']] = row['index']
            line_count += 1
    return index_lookup

def make_name_dict(label_csv):
    name_lookup = {}
    with open(label_csv, 'r') as f:
        csv_reader = csv.DictReader(f)
        line_count = 0
        for row in csv_reader:
            name_lookup[row['index']] = row['display_name']
            line_count += 1
    return name_lookup

def lookup_list(index_list, label_csv):
    label_list = []
    table = make_name_dict(label_csv)
    for item in index_list:
        label_list.append(table[item])
    return label_list

def preemphasis(signal,coeff=0.97):
    """perform preemphasis on the input signal.
    :param signal: The signal to filter.
    :param coeff: The preemphasis coefficient. 0 is none, default 0.97.
    :returns: the filtered signal.
    """
    return np.append(signal[0],signal[1:]-coeff*signal[:-1])

class AudioDataset(Dataset):
    def __init__(self, dataset_json_file, audio_conf, label_csv=None):
        """
        Dataset that manages audio recordings
        :param audio_conf: Dictionary containing the audio loading and preprocessing settings
        :param dataset_json_file
        """
        self.datapath = dataset_json_file
        with open(dataset_json_file, 'r') as fp:
            data_json = json.load(fp)

        self.data = data_json['data']
        self.audio_conf = audio_conf
        # print('---------------the {:s} dataloader---------------'.format(self.audio_conf.get('mode')))
        self.melbins = self.audio_conf.get('num_mel_bins')
        self.freqm = self.audio_conf.get('freqm')
        self.timem = self.audio_conf.get('timem')
        # print('now using following mask: {:d} freq, {:d} time'.format(self.audio_conf.get('freqm'), self.audio_conf.get('timem')))
        self.mixup = self.audio_conf.get('mixup')
        # print('now using mix-up with rate {:f}'.format(self.mixup))
        self.dataset = self.audio_conf.get('dataset')
        # print('now process ' + self.dataset)
        # dataset spectrogram mean and std, used to normalize the input
        self.norm_mean = self.audio_conf.get('mean')
        self.norm_std = self.audio_conf.get('std')
        # skip_norm is a flag that if you want to skip normalization to compute the normalization stats using src/get_norm_stats.py, if Ture, input normalization will be skipped for correctly calculating the stats.
        # set it as True ONLY when you are getting the normalization stats.
        self.skip_norm = self.audio_conf.get('skip_norm') if self.audio_conf.get('skip_norm') else False
        # if self.skip_norm:
        #     print('now skip normalization (use it ONLY when you are computing the normalization stats).')
        # else:
        #     print('use dataset mean {:.3f} and std {:.3f} to normalize the input.'.format(self.norm_mean, self.norm_std))
        # if add noise for data augmentation
        self.noise = self.audio_conf.get('noise')
        # if self.noise == True:
        #     print('now use noise augmentation')

        self.index_dict = make_index_dict(label_csv)
        self.label_num = len(self.index_dict)
        # print('number of classes is {:d}'.format(self.label_num))



    def _wav2fbank(self, filename, filename2=None):
        # mixup
        if filename2 == None:
            waveform, sr = torchaudio.load(filename)
            waveform = waveform - waveform.mean()
        # mixup
        else:
            waveform1, sr = torchaudio.load(filename)
            waveform2, _ = torchaudio.load(filename2)

            waveform1 = waveform1 - waveform1.mean()
            waveform2 = waveform2 - waveform2.mean()

            if waveform1.shape[1] != waveform2.shape[1]:
                if waveform1.shape[1] > waveform2.shape[1]:
                    # padding
                    temp_wav = torch.zeros(1, waveform1.shape[1])
                    temp_wav[0, 0:waveform2.shape[1]] = waveform2
                    waveform2 = temp_wav
                else:
                    # cutting
                    waveform2 = waveform2[0, 0:waveform1.shape[1]]

            # sample lambda from uniform distribution
            #mix_lambda = random.random()
            # sample lambda from beta distribtion
            mix_lambda = np.random.beta(10, 10)

            mix_waveform = mix_lambda * waveform1 + (1 - mix_lambda) * waveform2
            waveform = mix_waveform - mix_waveform.mean()

        fbank = torchaudio.compliance.kaldi.fbank(waveform, htk_compat=True, sample_frequency=sr, use_energy=False,
                                                  window_type='hanning', num_mel_bins=self.melbins, dither=0.0, frame_shift=10)

        target_length = self.audio_conf.get('target_length')
        n_frames = fbank.shape[0]

        p = target_length - n_frames

        # cut and pad
        if p > 0:
            m = torch.nn.ZeroPad2d((0, 0, 0, p))
            fbank = m(fbank)
        elif p < 0:
            fbank = fbank[0:target_length, :]

        if filename2 == None:
            return fbank, 0
        else:
            return fbank, mix_lambda

    def __getitem__(self, index):
        """
        returns: image, audio, nframes
        where image is a FloatTensor of size (3, H, W)
        audio is a FloatTensor of size (N_freq, N_frames) for spectrogram, or (N_frames) for waveform
        nframes is an integer
        """
        # do mix-up for this sample (controlled by the given mixup rate)
        if random.random() < self.mixup:
            datum = self.data[index]
            # find another sample to mix, also do balance sampling
            # sample the other sample from the multinomial distribution, will make the performance worse
            # mix_sample_idx = np.random.choice(len(self.data), p=self.sample_weight_file)
            # sample the other sample from the uniform distribution
            mix_sample_idx = random.randint(0, len(self.data)-1)
            mix_datum = self.data[mix_sample_idx]
            # get the mixed fbank
            fbank, mix_lambda = self._wav2fbank(datum['wav'], mix_datum['wav'])
            # initialize the label
            label_indices = np.zeros(self.label_num)
            # add sample 1 labels
            for label_str in datum['labels'].split(','):
                label_indices[int(self.index_dict[label_str])] += mix_lambda
            # add sample 2 labels
            for label_str in mix_datum['labels'].split(','):
                label_indices[int(self.index_dict[label_str])] += (1.0-mix_lambda)
            label_indices = torch.FloatTensor(label_indices)
        # if not do mixup
        else:
            datum = self.data[index]
            label_indices = np.zeros(self.label_num)
            fbank, mix_lambda = self._wav2fbank(datum['wav'])
            for label_str in datum['labels'].split(','):
                label_indices[int(self.index_dict[label_str])] = 1.0

            label_indices = torch.FloatTensor(label_indices)

        # SpecAug, not do for eval set
        freqm = torchaudio.transforms.FrequencyMasking(self.freqm)
        timem = torchaudio.transforms.TimeMasking(self.timem)
        fbank = torch.transpose(fbank, 0, 1)
        # this is just to satisfy new torchaudio version.
        fbank = fbank.unsqueeze(0)
        if self.freqm != 0:
            fbank = freqm(fbank)
        if self.timem != 0:
            fbank = timem(fbank)
        # squeeze back
        fbank = fbank.squeeze(0)
        fbank = torch.transpose(fbank, 0, 1)

        # normalize the input for both training and test
        if not self.skip_norm:
            fbank = (fbank - self.norm_mean) / (self.norm_std * 2)
        # skip normalization the input if you are trying to get the normalization stats.
        else:
            pass

        if self.noise == True:
            fbank = fbank + torch.rand(fbank.shape[0], fbank.shape[1]) * np.random.rand() / 10
            fbank = torch.roll(fbank, np.random.randint(-10, 10), 0)

        # the output fbank shape is [time_frame_num, frequency_bins], e.g., [1024, 128]
        return fbank, label_indices

    def __len__(self):
        return len(self.data)


class esc50(iData):
    use_path = False
    def __init__(self,args):
        self.args = args
        self.audio_conf = {'num_mel_bins': self.args["num_mel_bins"], 'target_length': self.args["target_length"], 'freqm': self.args["freqm"],
                      'timem': self.args["timem"], 'mixup': self.args["mixup"], 'dataset': "esc50",
                      'mode': 'train', 'mean': self.args["dataset_mean"], 'std': self.args["dataset_std"], 'noise': self.args["noise"]}

        self.val_audio_conf = {'num_mel_bins': self.args["num_mel_bins"], 'target_length': self.args["target_length"], 'freqm': 0, 'timem': 0,
                          'mixup': 0, 'dataset': "esc50",
                          'mode': 'evaluation', 'mean': self.args["dataset_mean"], 'std': self.args["dataset_std"], 'noise': False}

    def download_data(self):
        train_dataset = './data/esc50/data/datafiles/esc_train_data_{}.json'.format(self.args["fold"])
        test_dataset = './data/esc50/data/datafiles/esc_train_data_{}.json'.format(self.args["fold"])
        label_csv = './data/esc50/data/esc_class_labels_indices.csv'
        self.train_data = AudioDataset(dataset_json_file=train_dataset, label_csv=label_csv, audio_conf=self.audio_conf)

        self.test_data = AudioDataset(dataset_json_file=test_dataset, label_csv=label_csv, audio_conf=self.val_audio_conf)


class audioset16k(iData):
    use_path = False

    def __init__(self, args):
        self.args = args
        self.audio_conf = {'num_mel_bins': self.args["num_mel_bins"], 'target_length': self.args["target_length"],
                           'freqm': self.args["freqm"],
                           'timem': self.args["timem"], 'mixup': self.args["mixup"], 'dataset': "audioset16k",
                           'mode': 'train', 'mean': self.args["dataset_mean"], 'std': self.args["dataset_std"],
                           'noise': self.args["noise"]}

        self.val_audio_conf = {'num_mel_bins': self.args["num_mel_bins"], 'target_length': self.args["target_length"],
                               'freqm': 0, 'timem': 0,
                               'mixup': 0, 'dataset': "audioset16k",
                               'mode': 'evaluation', 'mean': self.args["dataset_mean"], 'std': self.args["dataset_std"],
                               'noise': False}

    def download_data(self):
        train_dataset = './data/audioset16k/datafiles/train.json'
        test_dataset = './data/audioset16k/datafiles/eval.json'
        label_csv = './data/audioset16k/class_labels_indices.csv'
        self.train_data = AudioDataset(train_dataset, label_csv=label_csv, audio_conf=self.audio_conf)

        self.test_data= AudioDataset(test_dataset, label_csv=label_csv, audio_conf=self.val_audio_conf)



class urbansound8k(iData):
    use_path = False

    def __init__(self, args):
        self.args = args
        self.audio_conf = {'num_mel_bins': self.args["num_mel_bins"], 'target_length': self.args["target_length"],
                           'freqm': self.args["freqm"],
                           'timem': self.args["timem"], 'mixup': self.args["mixup"], 'dataset': "urbansound8k",
                           'mode': 'train', 'mean': self.args["dataset_mean"], 'std': self.args["dataset_std"],
                           'noise': self.args["noise"]}

        self.val_audio_conf = {'num_mel_bins': self.args["num_mel_bins"], 'target_length': self.args["target_length"],
                               'freqm': 0, 'timem': 0,
                               'mixup': 0, 'dataset': "urbansound8k",
                               'mode': 'evaluation', 'mean': self.args["dataset_mean"], 'std': self.args["dataset_std"],
                               'noise': False}

    def download_data(self):
        train_dataset = './data/urbansound8k/data/datafiles/urbansound_train_data_{}.json'.format(self.args["fold"])
        test_dataset = './data/urbansound8k/data/datafiles/urbansound_train_data_{}.json'.format(self.args["fold"])
        label_csv = './data/urbansound8k/data/urbansound_class_labels_indices.csv'
        self.train_data, self.train_targets = AudioDataset(train_dataset, label_csv=label_csv, audio_conf=self.audio_conf)

        self.test_data, self.test_targets = AudioDataset(test_dataset, label_csv=label_csv, audio_conf=self.val_audio_conf)


import cv2
import torch.utils.data


class LoadData:
    """
    Class to laod the data
    """

    def __init__(self, data_dir, classes, cached_data_file, normVal=1.10):
        """
        :param data_dir: directory where the dataset is kept
        :param classes: number of classes in the dataset
        :param cached_data_file: location where cached file has to be stored
        :param normVal: normalization value, as defined in ERFNet paper
        """
        self.data_dir = data_dir
        self.classes = classes
        self.classWeights = np.ones(self.classes, dtype=np.float32)
        self.normVal = normVal
        self.mean = np.zeros(3, dtype=np.float32)
        self.std = np.zeros(3, dtype=np.float32)
        self.trainImList = list()
        self.valImList = list()
        self.testImList = list()
        self.trainAnnotList = list()
        self.valAnnotList = list()
        self.testAnnotList = list()
        self.cached_data_file = cached_data_file

    def compute_class_weights(self, histogram):
        """
        Helper function to compute the class weights
        :param histogram: distribution of class samples
        :return: None, but updates the classWeights variable
        """
        normHist = histogram / np.sum(histogram)
        for i in range(self.classes):
            self.classWeights[i] = 1 / (np.log(self.normVal + normHist[i]))

    def readFile(self, fileName, trainStg=False):
        """
        Function to read the data
        :param fileName: file that stores the image locations
        :param trainStg: if processing training or validation data
        :return: 0 if successful
        """
        if trainStg == True:
            global_hist = np.zeros(self.classes, dtype=np.float32)

        no_files = 0
        with open(self.data_dir + "/" + fileName, "r") as textFile:
            for line in textFile:
                # we expect the text file to contain the data in following format
                # <RGB Image>, <Label Image>
                line_arr = line.split(" ")
                img_file = ((self.data_dir).strip() + '/' + line_arr[0].strip()).strip()
                label_file = ((self.data_dir).strip() + '/' + line_arr[1].strip()).strip()
                label_file = label_file.replace("labelTrainIds", "labelIds")

                if trainStg == True:
                    self.trainImList.append(img_file)
                    self.trainAnnotList.append(label_file)
                else:
                    self.valImList.append(img_file)
                    self.valAnnotList.append(label_file)

                no_files += 1

        if trainStg == True:
            # divide the mean and std values by the sample space size
            self.mean /= no_files
            self.std /= no_files

            # compute the class imbalance information
            self.compute_class_weights(global_hist)
        return 0

    def readTest(self, path_list):
        for img_path in path_list:
            label_path = img_path.replace("leftImg8bit.png", "gtFine_labelIds.png").replace("leftImg8bit", "gtFine")
            # label_img = cv2.imread(label_path, 0)
            self.testImList.append(img_path)
            self.testAnnotList.append(label_path)

    def processData(self):
        """
        main.py calls this function
        We expect train.txt and val.txt files to be inside the data directory.
        :return:
        """
        print("Processing training data")
        return_val = self.readFile("train.txt", True)

        print("Processing validation data")
        return_val1 = self.readFile("val.txt")

        print("Processing test data")
        test_list = []
        for j in ["berlin", "bielefeld", "bonn", "leverkusen", "mainz", "munich"]:
            path = self.data_dir + "/leftImg8bit" + "/test/" + j
            test_list.extend(glob.glob(path + '/*.png'))
        return_val2 = self.readTest(test_list)

        print("Pickling data")
        if return_val == 0 and return_val1 == 0:
            data_dict = dict()
            data_dict["trainIm"] = self.trainImList
            data_dict["trainAnnot"] = self.trainAnnotList
            data_dict["valIm"] = self.valImList
            data_dict["valAnnot"] = self.valAnnotList
            data_dict["testIm"] = self.testImList
            data_dict["testAnnot"] = self.testAnnotList
            data_dict["classWeights"] = self.classWeights

            pickle.dump(data_dict, open(self.cached_data_file, "wb"))
            return data_dict
        return None

class Scale(object):
    """
    Randomly crop and resize the given PIL image with a probability of 0.5
    """

    def __init__(self, wi, he):
        """

        :param wi: width after resizing
        :param he: height after reszing
        """
        self.w = wi
        self.h = he

    def __call__(self, img, label):
        """
        :param img: RGB image
        :param label: semantic label image
        :return: resized images
        """
        # bilinear interpolation for RGB image
        img = cv2.resize(img, (self.w, self.h))
        # nearest neighbour interpolation for label image
        label = cv2.resize(label, (self.w, self.h), interpolation=cv2.INTER_NEAREST)

        return [img, label]


class RandomCropResize(object):
    """
    Randomly crop and resize the given PIL image with a probability of 0.5
    """

    def __init__(self, crop_area):
        """
        :param crop_area: area to be cropped (this is the max value and we select between o and crop area
        """
        self.cw = crop_area
        self.ch = crop_area

    def __call__(self, img, label):
        if random.random() < 0.5:
            h, w = img.shape[:2]
            x1 = random.randint(0, self.ch)
            y1 = random.randint(0, self.cw)

            img_crop = img[y1 : h - y1, x1 : w - x1]
            label_crop = label[y1 : h - y1, x1 : w - x1]

            img_crop = cv2.resize(img_crop, (w, h))
            label_crop = cv2.resize(label_crop, (w, h), interpolation=cv2.INTER_NEAREST)
            return img_crop, label_crop
        else:
            return [img, label]


class RandomCrop(object):
    """
    This class if for random cropping
    """

    def __init__(self, cropArea):
        """
        :param cropArea: amount of cropping (in pixels)
        """
        self.crop = cropArea

    def __call__(self, img, label):

        if random.random() < 0.5:
            h, w = img.shape[:2]
            img_crop = img[self.crop : h - self.crop, self.crop : w - self.crop]
            label_crop = label[self.crop : h - self.crop, self.crop : w - self.crop]
            return img_crop, label_crop
        else:
            return [img, label]


class RandomFlip(object):
    """Randomly horizontally flips the given PIL.Image with a probability of 0.5
    """

    def __call__(self, image, label):
        if random.random() < 0.5:
            x1 = 0  # random.randint(0, 1) #if you want to do vertical flip, uncomment this line
            if x1 == 0:
                image = cv2.flip(image, 0)  # horizontal flip
                label = cv2.flip(label, 0)  # horizontal flip
            else:
                image = cv2.flip(image, 1)  # veritcal flip
                label = cv2.flip(label, 1)  # veritcal flip
        return [image, label]

class RandomRotate(object):
    """Crops the given PIL.Image at a random location to have a region of
    the given size. size can be a tuple (target_height, target_width)
    or an integer, in which case the target will be of a square shape (size, size)
    """
    def __init__(self, angle=10):
        self.angle = angle

    def __call__(self, image, label):
        if random.random() < 0.5:
            height = image.shape[0]
            width = image.shape[1]
            center = (int(width/2), int(height/2))
            scale = 1
            trans = cv2.getRotationMatrix2D(center, self.angle, scale)
            image = cv2.warpAffine(image, trans, (width,height),flags=cv2.INTER_CUBIC)
            label = cv2.warpAffine(label, trans, (width,height),flags=cv2.INTER_CUBIC)
        return [image, label]


class Normalize(object):
    """Given mean: (R, G, B) and std: (R, G, B),
    will normalize each channel of the torch.*Tensor, i.e.
    channel = (channel - mean) / std
    """

    def __init__(self, mean, std):
        """
        :param mean: global mean computed from dataset
        :param std: global std computed from dataset
        """
        self.mean = mean
        self.std = std

    def __call__(self, image, label):
        image = image.astype(np.float32)
        for i in range(3):
            image[:, :, i] -= self.mean[i]
        for i in range(3):
            image[:, :, i] /= self.std[i]

        return [image, label]

class ToTensor(object):
    """
    This class converts the data to tensor so that it can be processed by PyTorch
    """

    def __init__(self, scale=1):
        """
        :param scale: ESPNet-C's output is 1/8th of original image size, so set this parameter accordingly
        """
        self.scale = scale  # original images are 2048 x 1024

    def __call__(self, image, label):

        if self.scale != 1:
            h, w = label.shape[:2]
            image = cv2.resize(image, (int(w), int(h)))
            label = cv2.resize(
                label,
                (int(w / self.scale), int(h / self.scale)),
                interpolation=cv2.INTER_NEAREST,
            )

        image = image.transpose((2, 0, 1))

        image_tensor = torch.from_numpy(image).div(255)
        label_tensor = torch.LongTensor(
            np.array(label, dtype=np.int)
        )  # torch.from_numpy(label)

        return [image_tensor, label_tensor]


class Compose(object):
    """Composes several transforms together.
    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, *args):
        for t in self.transforms:
            args = t(*args)
        return args

class MyDataset(torch.utils.data.Dataset):
    def __init__(self, imList, labelList, transform=None, args=None):
        self.args = args
        self.imList = imList
        self.labelList = labelList
        self.transform = transform

        if self.args is not None:
            self.moving_prob = np.zeros((len(imList), self.args["class_num"], 128, 128), dtype=np.float32)

        # 预加载所有数据到numpy数组（模仿CIFAR10）
        self._load_all_data()

    def _load_all_data(self):

        # 初始化数组
        num_samples = len(self.imList)

        # 先读取第一个样本来确定尺寸
        first_image = cv2.imread(self.imList[0])
        first_label = cv2.imread(self.labelList[0], 0)

        # 处理mask获取形状
        self._process_mask(first_label)

        # 获取图像尺寸
        h, w, c = first_image.shape

        # 创建numpy数组来存储所有数据
        self.data = np.zeros((num_samples, h, w, c), dtype=np.uint8)
        self.targets = np.zeros((num_samples, h, w), dtype=np.uint8)

        # 加载所有数据
        for i in range(num_samples):
            # 读取图像
            image = cv2.imread(self.imList[i])
            label = cv2.imread(self.labelList[i], 0)

            # 处理mask
            self._process_mask(label)

            # 存储到数组
            self.data[i] = image
            self.targets[i] = label


        # 如果需要，也可以保存Tensor版本
        self.images_tensor = torch.from_numpy(self.data).permute(0, 3, 1, 2).float() / 255.0
        self.labels_tensor = torch.from_numpy(self.targets).long()

    def _process_mask(self, label):
        """处理mask标签"""
        mask = [0, 7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]
        mask_zero = [1, 2, 3, 4, 5, 6, 9, 10, 14, 15, 16, 18, 29, 30, 34]

        for j in mask_zero:
            label[label == j] = 0
        for idx, j in enumerate(mask):
            label[label == j] = idx

        return label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """返回单个样本，应用transform"""
        image = self.data[idx]  # numpy数组 [H, W, C]
        label = self.targets[idx]  # numpy数组 [H, W]

        # 应用transform
        if self.transform:
            [image, label] = self.transform(image, label)

        if self.args is not None:
            moving_prob = self.moving_prob[idx]
            return image, label
        else:
            return image, label

    # 支持解包操作
    def __iter__(self):
        yield self.data, self.targets


class cityscapes(iData):
    use_path = False

    def __init__(self, args):
        self.args = args

        if not os.path.isfile(self.args["cached_data_file"]) or self.args["data_load"]:
            self.dataLoad = LoadData(self.args["data_dir"], self.args["class_num"], self.args["cached_data_file"])
            self.dataLoad = self.dataLoad.processData()
            if self.dataLoad is None:
                print("Error while pickling data. Please check.")
                exit(-1)
        else:
            self.dataLoad = pickle.load(open(args.cached_data_file, "rb"))


        self.info = {"std": [0.1829540508368939, 0.18656561047509476, 0.18447508988480435],
                "mean": [0.29010095242892997, 0.32808144844279574, 0.28696394422942517]}

        self.trainDataset_main = Compose(
            [
                Normalize(mean=self.info["mean"], std=self.info["std"]),
                Scale(688, 688),
                # myTransforms.RandomCropResize(32),
                RandomFlip(),
                # myTransforms.RandomRotate(),
                # myTransforms.RandomCrop(64).
                ToTensor(self.args["scaleIn"]),
                #
            ]
        )

        self.valDataset = Compose(
            [
                Normalize(mean=self.info["mean"], std=self.info["std"]),
                Scale(688, 688),
                ToTensor(self.args["scaleIn"]),
                #
            ]
        )

    def download_data(self):

        train_dataset = MyDataset(
            self.dataLoad["trainIm"],
            self.dataLoad["trainAnnot"],
            transform=self.trainDataset_main,
            args=self.args
        )

        test_dataset = MyDataset(
            self.dataLoad["valIm"],
            self.dataLoad["valAnnot"],
            transform=self.valDataset
        )


        self.train_data = train_dataset.data# 所有训练图像的拼接张量
        self.train_targets = train_dataset.targets  # 所有训练标签的拼接张量

        self.test_data = test_dataset.data  # 所有测试图像的拼接张量
        self.test_targets = test_dataset.targets  # 所有测试标签的拼接张量


