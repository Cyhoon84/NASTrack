import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.utils.load_text import load_text
import os

#external database compared with OSTrack
class UAVDT(BaseDataset):
    """ OTB-2015 dataset
    Publication:
        Object Tracking Benchmark
        Wu, Yi, Jongwoo Lim, and Ming-hsuan Yan
        TPAMI, 2015
        http://faculty.ucmerced.edu/mhyang/papers/pami15_tracking_benchmark.pdf
    Download the dataset from http://cvlab.hanyang.ac.kr/tracker_benchmark/index.html
    """
    def __init__(self):
        super().__init__()
        self.base_path = self.env_settings.uavdt_path
        self.sequence_info_list = self._get_sequence_info_list()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_info_list])

    def _construct_sequence(self, sequence_info):
        sequence_path = sequence_info['path']
        nz = sequence_info['nz']
        ext = sequence_info['ext']
        start_frame = sequence_info['startFrame']
        end_frame = sequence_info['endFrame']

        init_omit = 0
        if 'initOmit' in sequence_info:
            init_omit = sequence_info['initOmit']

        #frames = ['{base_path}/{sequence_path}/{frame:0{nz}}.{ext}'.format(base_path=self.base_path, sequence_path=sequence_path, frame=frame_num, nz=nz, ext=ext) for frame_num in range(start_frame+init_omit, end_frame+1)]
        
        frames = [f"{self.base_path}/{sequence_path}/img{frame_num:0>{sequence_info['nz']}}.{ext}" for frame_num in range(start_frame+init_omit, end_frame+1)]
        anno_path = '{}/{}'.format(self.base_path, sequence_info['anno_path'])

        # NOTE: OTB has some weird annos which panda cannot handle
        ground_truth_rect = load_text(str(anno_path), delimiter=(',', None), dtype=np.float64, backend='numpy')

        return Sequence(sequence_info['name'], frames, 'uavdt', ground_truth_rect[init_omit:,:],object_class="something")

    def __len__(self):
        return len(self.sequence_info_list)

    def _get_sequence_info_list(self):
        seq = []
        files = os.listdir(self.base_path)

        for filename in files:
            framenum = len(os.listdir(f"{self.base_path}/{filename}")) - 1    #dtb的结构是Animals\img\00XXX.jpg    img同级目录下是gt  这里的结构是S1301下面同时放anon和各种img（原始数据集格式不是这样
            seq.append({"name":filename, "path":f"{filename}", "startFrame":1, "endFrame":framenum,"nz": 6, "ext": "jpg","anno_path":f"{filename}/{filename}_gt.txt"})
    
        return seq