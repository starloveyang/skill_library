"""
@LiuXin--2025.06.03
基于ACT模型的测试脚本，在fake数据集上进行相关的测试
只针对相关的rgb图像进行操作

"""
import logging, torch, os, pickle, argparse, IPython, warnings, json, yaml, datetime, glob

from utils.utils_dataset_Inference import load_data_inference as load_data
from utils.utils_model import make_policy
from utils.utils_inference import inference_bc

warnings.filterwarnings("ignore")
e = IPython.embed

os.environ['CUDA_VISIBLE_DEVICES'] = "0"

class main:
    def __init__(self):
        pass
    def inference_main(self, args, camera_name = None):
        assert len(args.policy_class) == len(args.base_path), "Policy_class and base_path should have same dimension"
        policy_dict = dict()
        camera_names, checkout_paths, norm_states, state_names = [], [], [], []

        for policy_class, base_path in zip(args.policy_class, args.base_path):
            json_p = os.path.join(base_path, "*.json")
            json_files = glob.glob(json_p)

            with open(json_files[0], "r") as file:
                policy_config = json.load(file)

            pop_element = policy_config.pop("task_name")
            checkout_paths.append((policy_class, policy_config.pop("checkpoint_path")))
            norm_states.append((policy_class, policy_config.pop("states")))
            camera_names.extend(policy_config["camera_names"])
            state_names.extend(policy_config.pop("state_names"))
            policy_dict[policy_class] = policy_config

        assert len(args.task_name) == 1, "Single inference just have one task!!"

        log_path = os.path.join(args.log_path, args.task_name[0])

        if not os.path.exists(log_path):
            os.makedirs(log_path)

        # 假设当前训练过程中有很多数据集，我只需要取其中的某个数据集
        for index, (dataset_name, cam_name) in enumerate(camera_names):

            if dataset_name == args.task_name[0]:
                camera_name = cam_name
                state_name = state_names[index]

            else:
                raise ImportError

        val_dataset, all_dataset_len, all_path = load_data(camera_names=camera_name,
                                                           file_paths=[(args.task_name[0], args.root_path)],
                                                           norm_stats=norm_states[0][1], state_name=state_name)
        policy_cuda_dict = dict()

        for index, policy_name in enumerate(policy_dict.keys()):
            policy, _ = make_policy(policy_class=policy_name, policy_config=policy_dict[policy_name])

            start_time = datetime.datetime.now()
            best_policy_path = os.path.join(checkout_paths[index][1], "policy_best.ckpt")
            policy.load_state_dict(torch.load(best_policy_path))
            policy.cuda()

            end_time = datetime.datetime.now()
            logging.warning("加载模型的消耗时间为{}".format((end_time - start_time).total_seconds() * 1000))

            policy_cuda_dict[policy_name] = policy

        # 开始推理
        for policy_name in policy_cuda_dict.keys():

            config = {
                'chunk_size': policy_dict[policy_name]["num_queries"],
                "log_path": log_path,
                "policy_class": policy_name,
                "dataset": val_dataset,
                "all_dataset_len": all_dataset_len,
                "norm_stats": norm_states[0][1],
                "policy": policy_cuda_dict[policy_name],
                "MaxEpoch": 1,
                "all_dataset_path": all_path,
                "data_name": args.task_name[0]
            }

            if inference_bc(config=config):
                pass

            else:
                logging.error(f"error!!!{policy_name}")

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--policy_class', default=["HIT"])
    parser.add_argument("--base_path", default=['/media/js/KINGSTON/XinLiu/First_article/2025.10.15--第一次论文重投/Exp/CKpt/sim_transfer_cube_scripted/HIT'])
    parser.add_argument("--task_name", default=['sim_transfer_cube_scripted'])
    parser.add_argument("--log_path", default='/home/js/Users/LiuXin/EnfBIl/Model_test/configs/')
    parser.add_argument("--root_path", default='/media/js/KINGSTON/XinLiu/First_article/2025.10.15--第一次论文重投/Dataset&ckpt/Dataset/sim_transfer_cube_scripted/Test')
    args = parser.parse_args()

    main().inference_main(args=args)