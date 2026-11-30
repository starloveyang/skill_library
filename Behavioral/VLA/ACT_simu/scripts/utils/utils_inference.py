import logging, torch, IPython, warnings, time, math, datetime
import os.path
import numpy as np

from tqdm import tqdm
from utils.utils_extra import forward_pass_inference, compute_mean

warnings.filterwarnings("ignore")
e = IPython.embed

# TODO 修改相应的代码，将其转变成只需要相关的测试集，数据集是按照顺序进行输入，计算一个batch下当前数据集的每个中的当前时刻的损失

def inference_bc(config):

    chunk_size, log_path, policy_class, data_label = config["chunk_size"], config["log_path"], config["policy_class"], config["data_name"]

    log_tex = f"{log_path}/{time.time()}_{data_label}_{policy_class}_inference_log.txt"
    policy = config["policy"]
    all_dataset_path = config["all_dataset_path"]

    try:

        with open(log_tex, 'w') as f:

            with torch.inference_mode():
                policy.eval()

                for epoch in tqdm(range(config["MaxEpoch"])):

                    for index, _ in enumerate(config["all_dataset_len"]):

                        time.sleep(2)
                        statues = 0
                        index_len = config["all_dataset_len"][index][0]  # The dimensional is length of the dataset(index).

                        for count in range(0, index_len, chunk_size):

                            image_data, qpos_data, all_action = config["dataset"].getdata(index=index, start_ts=count, len_action=chunk_size)

                            if count == 0:
                                qpos_data = qpos_data

                            else:
                                qpos_data = forward_actions[-1, :][-1, :]

                            print("当前的index是{}".format(count))

                            start_time_1 = datetime.datetime.now()

                            forward_actions = forward_pass_inference(image_data=image_data, qpos_data=qpos_data, action_data=None, policy=policy)

                            end_time_1 = datetime.datetime.now()
                            time_ = ((end_time_1 - start_time_1).total_seconds() * 1000)
                            print("当前的推理时间是{} ms".format(time_))
                            validation_summary, predict_actions_true, label_actions_true = compute_mean(forward_actions=forward_actions, norm_stats=config["norm_stats"], label_actions=all_action)

                            for label_action, predict_actions in zip(label_actions_true, predict_actions_true):

                                label_action_ = list(np.around(label_action,3))
                                predict_actions_ = list(np.around(predict_actions,3))

                                if statues == 0:

                                    f.write(f"当前是第{epoch}次的第{index}个数据集, {os.path.basename(all_dataset_path[0][index])}" + "\n")
                                    statues += 1

                                f.write("label" + str(label_action_))
                                f.write('\n')

                                f.write("predict" + str(predict_actions_))
                                f.write('\n')
        return True

    except Exception as error:

        logging.error(f"Error is {error}")

if __name__ == '__main__':
    pass
