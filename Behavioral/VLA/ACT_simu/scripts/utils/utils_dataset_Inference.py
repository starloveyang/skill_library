"""
@LINXIN

   --对数据集做了一层封装，所有外层的数据集都通过Global函数进行调用

"""

import numpy as np
import torch, IPython, warnings, json,argparse, cv2, logging
from utils.utils_datapro_Inference import data_process, process_file
from torchvision.transforms import v2

e = IPython.embed
warnings.filterwarnings("ignore")
transform = v2.Compose([v2.Resize((16 * 14, 22 * 14))])
normalize = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# 针对aloha数据集的特殊操作
def decode_img(img):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

class EpisodicDataset(torch.utils.data.Dataset):

    def __init__(self, episode_ids, norm_stats, camera_names, path_index, state_name):

        super(EpisodicDataset).__init__()

        self.norm_stats = norm_stats
        self.episode_ids = episode_ids
        self.camera_names = camera_names
        self.path_index = path_index

        self.states, self.actions, self.image_dict, self.original_action_shapes = [], [], [], []

        for index_path, (dataset_name, dataset) in enumerate(self.episode_ids):

            all_state, all_actions, image_dict, all_shape = process_file(camera_names=camera_names, H5py_list=dataset,
                                                              state_name = state_name, path_index=self.path_index[index_path][1])
            self.states.extend(all_state)
            self.actions.extend(all_actions)
            self.original_action_shapes.extend(all_shape)

            self.image_dict.extend(image_dict)

        logging.warning(f"state shape is {len(self.states)}")

        logging.warning("Dataset Process success!!")

    def getdata(self, index, start_ts, len_action, history_state=None):

        """index:表示当前选取的哪个数据集，start_index 表示当前选取的哪个数据集中的哪个位置"""

        qpos = self.states[index][start_ts]
        qpos_data = torch.from_numpy(qpos)
        all_action = self.actions[index][start_ts + 1: start_ts + 1 + len_action, :]

        if history_state is not None:
            history_states = np.zeros((history_state.shape[0] + 1, history_state.shape[1]))
            history_states[0:history_state.shape[0], :] = history_state
            history_states[history_state.shape[0]:, :] = qpos

        image_dict = dict()

        for _, cam_name, camera_dataset in self.image_dict[index]:

            image_dict[cam_name] = camera_dataset[start_ts]

        all_cam_images = []

        for cam_name in image_dict.keys():
            all_cam_images.append(image_dict[cam_name])

        all_cam_images = np.stack(all_cam_images, axis=0)
        image_data = torch.from_numpy(all_cam_images)

        image_data = torch.einsum(' k h w c -> k c h w', image_data)
        image_data = image_data / 255.0

        image = transform(normalize(image_data))

        qpos_data = (qpos_data - np.asarray(self.norm_stats["state_mean"])) / np.asarray(self.norm_stats["state_std"])
        
        return image, qpos_data, all_action

class VLADataset(object):

    def __init__(self, file_path):

        self.all_eps = []

        for dataset_name, dataset_path in file_path:

            self.all_eps.append((dataset_name, data_process(filepath=dataset_path)))

        logging.info("#################################")

def load_data_inference(camera_names, file_paths, norm_stats, state_name):

    Vla = VLADataset(file_path=file_paths)

    all_eps = Vla.all_eps
    all_dataset_path_index = []
    all_path = []

    for dataset_name, dataset_all_eps in all_eps:

        all_dataset_path_index.append((dataset_name, np.arange(0, len(dataset_all_eps))))

        all_path.append(dataset_all_eps)

    val_dataset = EpisodicDataset(episode_ids=all_eps, state_name=state_name, norm_stats=norm_stats, camera_names = camera_names, path_index=all_dataset_path_index)

    all_shape = val_dataset.original_action_shapes

    return val_dataset, all_shape, all_path

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--save_path', type=str,
                        default="/home/rebot801/LIuXin/MLA/test/configs/dataset_stat.json",
                        help="JSON file path to save the dataset statistics.")

    parser.add_argument('--dataset_config', type=str,
                        default="/home/rebot801/LIuXin/MLA/test/configs/dataset.json",)

    parser.add_argument('--camera_name_path', type=str,
                        default="/home/rebot801/LIuXin/MLA/test/configs/dataset_img.json")
    parser.add_argument('--data_name', type=str,
                        default="roboset")

    args = parser.parse_args()
    val_dataset, all_shape, norm_stats = load_data_inference(args=args, camera_names=["rgb_left","rgb_right","rgb_top","d_left","d_right","d_top",])

    for index in range(len(all_shape)):
        index_len = all_shape[index][0]

        for count in range(index_len):

            image_data, qpos_data, all_action, states = val_dataset.getdata(index=index, start_ts=count, len_action=30)



