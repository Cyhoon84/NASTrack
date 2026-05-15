import numpy as np
import pandas as pd


def load_text_numpy(path, delimiter, dtype,nfs = False):
    if isinstance(delimiter, (tuple, list)):
        for d in delimiter:
            try:
                ground_truth_rect = np.loadtxt(path, delimiter=d, dtype=dtype)
                return ground_truth_rect
            except:
                pass

        raise Exception('Could not read file {}'.format(path))
    else:
        if nfs:
            ground_truth_rect = np.loadtxt(path,usecols=(1, 2, 3, 4), delimiter=delimiter, dtype=dtype)
            ground_truth_rect = box_xyyx_to_xywh_numpy(ground_truth_rect)

        else:
            ground_truth_rect = np.loadtxt(path, delimiter=delimiter, dtype=dtype)

        return ground_truth_rect


def load_text_pandas(path, delimiter, dtype):
    if isinstance(delimiter, (tuple, list)):
        for d in delimiter:
            try:
                ground_truth_rect = pd.read_csv(path, delimiter=d, header=None, dtype=dtype, na_filter=False,
                                                low_memory=False).values
                return ground_truth_rect
            except Exception as e:
                pass

        raise Exception('Could not read file {}'.format(path))
    else:
        ground_truth_rect = pd.read_csv(path, delimiter=delimiter, header=None, dtype=dtype, na_filter=False,
                                        low_memory=False).values
        return ground_truth_rect


def load_text(path, delimiter=' ', dtype=np.float32, backend='numpy',nfs = False):
    if backend == 'numpy':
        return load_text_numpy(path, delimiter, dtype,nfs = nfs)
    elif backend == 'pandas':
        return load_text_pandas(path, delimiter, dtype)


def load_str(path):
    with open(path, "r") as f:
        text_str = f.readline().strip().lower()
    return text_str

def box_xyyx_to_xywh_numpy(boxes):
    """
    Convert boxes from [x, y, w, h] to [x1, y1, x2, y2]
    :param boxes: numpy array of shape (N, 4)
    :return: numpy array of shape (N, 4)
    """
    x = boxes[:, 0]
    y = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    w = x2 - x
    h = y2 - y
    return np.stack([x, y, w, h], axis=1)