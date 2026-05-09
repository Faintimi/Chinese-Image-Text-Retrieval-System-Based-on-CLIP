import time
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image
import numpy as np
import warnings

warnings.filterwarnings("ignore")
# 加载模型和处理器
model = CLIPModel.from_pretrained("/root/model/clip-vit-large-patch14")
processor = CLIPProcessor.from_pretrained("/root/model/clip-vit-large-patch14")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


# 函数：生成文本嵌入
def text_embedding(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        embedding = model.get_text_features(**inputs)
    return embedding.cpu().numpy()


def get_image_embedding(image_path):
    try:
        # 从本地路径读入图片
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
        return image_features.cpu().numpy()
    except Exception as e:
        print(f"Error loading image {e}")
        return None


def cosine_similarity(vec1, vec2):
    # 将列表转换为numpy数组
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2.T) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


def calulate_similarity(query, candidates, query_type="text"):
    if query_type == "text":
        query_embedding = text_embedding(query).tolist()  # 转换为可序列化格式
    elif query_type == "image":
        query_embedding = get_image_embedding(query)
        if query_embedding is None:
            raise ValueError("Error loading image")
        query_embedding = query_embedding.tolist()
    else:
        raise ValueError("query_type must be 'text' or 'image'")

    similarities = []
    for candidate, candidate_embedding in zip(candidates, Image_embedding):
        similarity_score = cosine_similarity(query_embedding, candidate_embedding)
        similarities.append((candidate, float(similarity_score)))  # 确保similarity_score是float类型

    # 获取相似度最大的图片
    best_similarity_score = max(similarities, key=lambda x: x[1])[1]
    best_image_path = max(similarities, key=lambda x: x[1])[0]
    return {"similarities": similarities, "best_match": best_image_path, "best_similarity_score": best_similarity_score}


def getImage_embedding(candidates):
    # 生成候选嵌入
    result = []
    before_time = time.time()
    for candidate in candidates:
        candidate_embedding = get_image_embedding(candidate)
        result.append(candidate_embedding)
    after_time = time.time()
    print(f"Time taken to generate image embeddings: {after_time - before_time:.2f} seconds")
    return result


# 实例调用
candidates = [f"Data/image{i}.png" for i in range(1, 6)]
Image_embedding = getImage_embedding(candidates)
query = "一张老虎的照片"
query_type = "text"
similarity_result = calulate_similarity(query, candidates, query_type)
# print("similarities result:",similarity_result)
print("query:", query)
print("best_match:", similarity_result["best_match"])


