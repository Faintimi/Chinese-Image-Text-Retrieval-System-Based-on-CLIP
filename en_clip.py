import torch
import clip
from PIL import Image

# 加载模型和预处理
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)//通过这句clip.load加载模型


image = preprocess(Image.open('image/皮卡丘.png')).unsqueeze(0).to(device)
input_texts=["杰尼龟","妙娃种子","小火龙","皮卡丘"]



# 支持一张图片(Image)或多张图片(List[Image])输入，输出归一化特征向量
img_embedding = model.encode_image(image)  #图片变为特征
# 支持一条文本(str)或多条文本(List[str])输入，输出归一化特征向量

text = clip.tokenize(["杰尼龟", "妙娃种子", "小火龙", "皮卡丘"]).to(device)
###文字进过分词器后再进入特征提取器

with torch.no_grad():##防止产生梯度
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)

    # 计算相似度
similarity = (image_features @ text_features.T).softmax(dim=-1)
print("Similarity:", similarity)




# 输入图片列表（假设图片是 png 格式）
input_imgs = [
    Image.open('过年对联.png'),  # 修改为 png 格式
    Image.open('圣诞装饰.png'),
    Image.open('过年喜庆.png'),  # 修改为 png 格式
    Image.open('对联.png')       # 修改为 png 格式
]

# 输入文本
input_text = "过年红色对联"
# 预处理图片并编码
image_inputs = torch.stack([preprocess(img).to(device) for img in input_imgs])
with torch.no_grad():
    image_features = model.encode_image(image_inputs)  # 编码图片

# 预处理文本并编码
text_input = clip.tokenize([input_text]).to(device)
with torch.no_grad():
    text_features = model.encode_text(text_input)  # 编码文本

# 计算相似度（余弦相似度）
similarity = (text_features @ image_features.T).softmax(dim=-1)  # 计算相似度并归一化
similarity = similarity.cpu().numpy().flatten()  # 转换为 numpy 数组

# 输出结果
print("相似度:", similarity)
most_similar_index = similarity.argmax()  # 找到最相似的图片索引
most_similar_image = input_imgs[most_similar_index]  # 获取最相似的图片

print(f"最匹配的图片是第 {most_similar_index + 1} 张")
most_similar_image.show()  # 显示最匹配的图片