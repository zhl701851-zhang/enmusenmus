import os

# 【请修改这里】替换为包含那些 .json.gz 文件的文件夹路径
# 比如：/media/zhang/.../enmus/data/datasets/mp3d/v1/train/content/
folder_path = "/media/zhang/b39dcdeb-616d-4cbd-a043-009819e48c05/enmus/data/datasets/single_source/mp3d/v1/train/content"

print(f"正在扫描文件夹: {folder_path} ...")

scene_ids = []

try:
    # 遍历文件夹下所有文件
    for filename in os.listdir(folder_path):
        # 只看 .json.gz 结尾的文件
        if filename.endswith(".json.gz"):
            # 如果文件名叫 train.json.gz，它是总索引，通常不作为场景ID
            if filename == "train.json.gz":
                continue

            # 提取文件名中的场景 ID (去掉 .json.gz 后缀)
            # 例如: "1LXtFkjw3qL.json.gz" -> "1LXtFkjw3qL"
            scene_id = filename.replace(".json.gz", "")
            scene_ids.append(scene_id)

    # 排序并去重
    scene_ids = sorted(list(set(scene_ids)))

    print(f"✅ 扫描完成！共发现 {len(scene_ids)} 个场景。")
    print("-" * 30)
    print("场景 ID 列表 (可直接复制到 yaml):")
    print(scene_ids)
    print("-" * 30)

except FileNotFoundError:
    print("❌ 错误：找不到文件夹。请检查 folder_path 是否正确。")