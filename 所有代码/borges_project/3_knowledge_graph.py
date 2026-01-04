import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from matplotlib_venn import venn2
import re

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

try:
    df = pd.read_csv("preprocessed_texts.csv", encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv("preprocessed_texts.csv", encoding='gbk')

entity_normalization = {
    'borges': 'Jorge Luis Borges',
    'jorge luis borges': 'Jorge Luis Borges',
    'jorge borges': 'Jorge Luis Borges',
    'buenos aires': 'Buenos Aires',
    'argentina': 'Argentina',
    'laberinto': 'Labyrinth',
    'laberintos': 'Labyrinth',
    'tiempo': 'Time',
    'tiempos': 'Time',
    'memoria': 'Memory',
    'memorias': 'Memory',
    'libro': 'Book',
    'libros': 'Book',
    'literatura': 'Literature',
    'literario': 'Literature'
}

def extract_entity_relations(df, category_value):
    target_df = df[df['category'] == category_value].copy()
    relations = defaultdict(int)
    entity_freq = Counter()
    
    for idx, row in target_df.iterrows():
        entities = []
        if pd.isna(row['entities']):
            continue
        try:
            entities_raw = eval(str(row['entities']))
            for item in entities_raw:
                if isinstance(item, (tuple, list)) and len(item) >= 1:
                    for subitem in item:
                        if isinstance(subitem, str) and subitem.strip():
                            entities.append(subitem.strip())
                            break
        except:
            continue
        
        normalized_entities = []
        for ent in entities:
            normalized_ent = entity_normalization.get(ent.lower(), ent)
            if len(normalized_ent) >= 2 and not normalized_ent.replace(' ', '').isdigit():
                normalized_entities.append(normalized_ent)
        
        entity_freq.update(normalized_entities)
        for i in range(len(normalized_entities)):
            for j in range(i+1, len(normalized_entities)):
                relation_key = tuple(sorted([normalized_entities[i], normalized_entities[j]]))
                relations[relation_key] += 1
    
    return entity_freq, relations

print("开始提取实体和关系...")
self_entity_freq, self_relations = extract_entity_relations(df, 'self_writing')
other_entity_freq, other_relations = extract_entity_relations(df, 'other_writing')

print(f"\n自我书写：提取到 {len(self_entity_freq)} 个实体，{len(self_relations)} 个关系")
print(f"他者建构：提取到 {len(other_entity_freq)} 个实体，{len(other_relations)} 个关系")

def build_graph(entity_freq, relations, title):
    if not entity_freq:
        print(f"❌ {title}无有效实体，跳过图谱生成")
        return None
    G = nx.Graph()
    top_entities = entity_freq.most_common(15)
    for entity, freq in top_entities:
        G.add_node(entity, size=freq*20)
    
    for (ent1, ent2), weight in relations.items():
        if ent1 in G.nodes and ent2 in G.nodes:
            G.add_edge(ent1, ent2, weight=weight)
    
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=0.15, iterations=20)
    node_sizes = [G.nodes[node]['size'] for node in G.nodes]
    edge_weights = [G.edges[edge]['weight']/100 for edge in G.edges]
    
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='#3498db' if '自我' in title else '#e74c3c', alpha=0.8)
    nx.draw_networkx_edges(G, pos, width=edge_weights, edge_color='#95a5a6', alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=10, font_family='SimHei')
    
    plt.title(f'{title}知识图谱（Top15实体）', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'{title}_知识图谱.png', dpi=300, bbox_inches='tight')
    print(f"✅ {title}图谱已保存为：{title}_知识图谱.png")
    plt.close()
    return G

print("\n开始构建知识图谱...")
self_graph = build_graph(self_entity_freq, self_relations, '自我书写')
other_graph = build_graph(other_entity_freq, other_relations, '他者建构')

self_entities = set(self_entity_freq.keys())
other_entities = set(other_entity_freq.keys())
common_entities = self_entities & other_entities
union_entities = self_entities | other_entities
entity_overlap = len(common_entities)/len(union_entities) if union_entities else 0

def graph_density(G):
    if not G or len(G.nodes) < 2:
        return 0.0
    n = len(G.nodes)
    max_edges = n*(n-1)/2
    return len(G.edges)/max_edges if max_edges >0 else 0

self_density = graph_density(self_graph)
other_density = graph_density(other_graph)

print("\n" + "="*50)
print("=== 知识图谱量化对比结果 ===")
print("="*50)
print(f"实体重叠度：{entity_overlap:.3f}（共通实体：{', '.join(common_entities) if common_entities else '无'}）")
print(f"自我书写：实体数{len(self_entities)} | 图谱密度{self_density:.3f}")
print(f"他者建构：实体数{len(other_entities)} | 图谱密度{other_density:.3f}")
print("="*50)

plt.figure(figsize=(8,6))
if union_entities:
    venn2(subsets=(len(self_entities)-len(common_entities), len(other_entities)-len(common_entities), len(common_entities)),
          set_labels=('自我书写实体', '他者建构实体'), alpha=0.7, set_colors=('#3498db', '#e74c3c'))
    plt.title(f'实体重叠度对比（重叠率：{entity_overlap:.1%}）')
else:
    plt.text(0.5,0.5,'未提取到有效实体', ha='center', va='center', fontsize=14)
    plt.axis('off')
plt.savefig('实体_venn图.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ Venn图已保存为：实体_venn图.png")