import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import matplotlib.pyplot as plt
import seaborn as sns
from gensim.models import LdaModel
from gensim.corpora import Dictionary
from wordcloud import WordCloud
from nltk.corpus import stopwords

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

df = pd.read_csv("preprocessed_texts.csv")

model = SentenceTransformer(r'C:\Users\Lenovo\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2\snapshots\all-MiniLM-L6-v2')

df['semantic_vector'] = df['clean_text'].apply(lambda x: model.encode(x, convert_to_tensor=False))

self_vectors = np.array(df[df['category']=='self_writing']['semantic_vector'].tolist())
other_vectors = np.array(df[df['category']=='other_writing']['semantic_vector'].tolist())

def cosine_similarity_matrix(vectors1, vectors2):
    return util.cos_sim(vectors1, vectors2).numpy()

self_sim_matrix = cosine_similarity_matrix(self_vectors, self_vectors)
other_sim_matrix = cosine_similarity_matrix(other_vectors, other_vectors)
cross_sim_matrix = cosine_similarity_matrix(self_vectors, other_vectors)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.heatmap(self_sim_matrix, annot=True, cmap='RdYlBu_r', vmin=-1, vmax=1,
            xticklabels=[f'自我{i+1}' for i in range(len(self_sim_matrix))],
            yticklabels=[f'自我{i+1}' for i in range(len(self_sim_matrix))],
            ax=axes[0])
axes[0].set_title('自我书写文本内部语义相似度')

sns.heatmap(other_sim_matrix, annot=True, cmap='RdYlBu_r', vmin=-1, vmax=1,
            xticklabels=[f'他者{i+1}' for i in range(len(other_sim_matrix))],
            yticklabels=[f'他者{i+1}' for i in range(len(other_sim_matrix))],
            ax=axes[1])
axes[1].set_title('他者建构文本内部语义相似度')

sns.heatmap(cross_sim_matrix, annot=True, cmap='RdYlBu_r', vmin=-1, vmax=1,
            xticklabels=[f'他者{i+1}' for i in range(len(other_vectors))],
            yticklabels=[f'自我{i+1}' for i in range(len(self_vectors))],
            ax=axes[2])
axes[2].set_title('自我书写vs他者建构跨视角语义相似度')

plt.tight_layout()
plt.savefig('semantic_similarity_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# 关键修正：从clean_text列分割词列表（替代不存在的clean_tokens列）
self_all_tokens = df[df['category']=='self_writing']['clean_text'].str.split().sum()
other_all_tokens = df[df['category']=='other_writing']['clean_text'].str.split().sum()

dictionary = Dictionary([self_all_tokens, other_all_tokens])
corpus = [dictionary.doc2bow(tokens) for tokens in [self_all_tokens, other_all_tokens]]

lda_model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=3, random_state=42)

print("\n=== 自我书写主题分布 ===")
self_topic_dist = lda_model.get_document_topics(corpus[0])
for topic_id, prob in sorted(self_topic_dist, key=lambda x: x[1], reverse=True):
    print(f"主题{topic_id+1}（概率：{prob:.3f}）：{lda_model.show_topic(topic_id, topn=10)}")

print("\n=== 他者建构主题分布 ===")
other_topic_dist = lda_model.get_document_topics(corpus[1])
for topic_id, prob in sorted(other_topic_dist, key=lambda x: x[1], reverse=True):
    print(f"主题{topic_id+1}（概率：{prob:.3f}）：{lda_model.show_topic(topic_id, topn=10)}")

stopwords_es = set(stopwords.words('spanish'))
stopwords_en = set(stopwords.words('english'))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

self_text = ' '.join(self_all_tokens)
wordcloud_self = WordCloud(width=800, height=400, background_color='white',
                           stopwords=stopwords_es, font_path='msyh.ttc').generate(self_text)
axes[0].imshow(wordcloud_self, interpolation='bilinear')
axes[0].axis('off')
axes[0].set_title('自我书写核心语义词云')

other_text = ' '.join(other_all_tokens)
wordcloud_other = WordCloud(width=800, height=400, background_color='white',
                            stopwords=stopwords_es.union(stopwords_en), font_path='msyh.ttc').generate(other_text)
axes[1].imshow(wordcloud_other, interpolation='bilinear')
axes[1].axis('off')
axes[1].set_title('他者建构核心语义词云')

plt.tight_layout()
plt.savefig('topic_wordcloud.png', dpi=300, bbox_inches='tight')
plt.show()