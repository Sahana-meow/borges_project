import os
import spacy
import csv
from nltk.corpus import stopwords
from nltk.downloader import download

download('stopwords')

nlp_es = spacy.load("es_core_news_md")
nlp_es.max_length = 2000000
nlp_en = spacy.load("en_core_web_md")
nlp_en.max_length = 2000000

stopwords_es = set(stopwords.words('spanish'))
stopwords_en = set(stopwords.words('english'))

def preprocess_text(text, lang='es'):
    nlp = nlp_es if lang == 'es' else nlp_en
    max_chunk_length = 500000
    chunks = [text[i:i + max_chunk_length] for i in range(0, len(text), max_chunk_length)]
    
    all_tokens = []
    all_entities = []
    
    for chunk in chunks:
        doc = nlp(chunk.lower())
        valid_pos = ['NOUN', 'VERB', 'ADJ']
        tokens = [token.lemma_ for token in doc if 
                  token.text not in (stopwords_es if lang == 'es' else stopwords_en) and
                  not token.is_punct and not token.is_digit and
                  token.pos_ in valid_pos]
        all_tokens.extend(tokens)
        
        entities = [(ent.text.strip(), ent.label_) for ent in doc.ents if 
                   ent.label_ in ['PER', 'LOC', 'ORG', 'MISC']]
        all_entities.extend(entities)
    
    return {
        'clean_tokens': all_tokens,
        'entities': all_entities,
        'clean_text': ' '.join(all_tokens)
    }

def main():
    data_dir = 'borges_data'
    self_dir = os.path.join(data_dir, 'self_writing')
    other_dir = os.path.join(data_dir, 'other_writing')
    
    results = []
    
    for filename in os.listdir(self_dir):
        if filename.endswith('.txt'):
            with open(os.path.join(self_dir, filename), 'r', encoding='utf-8') as f:
                text = f.read()
            preprocessed = preprocess_text(text, lang='es')
            results.append({
                'filename': filename,
                'category': 'self_writing',
                'clean_text': preprocessed['clean_text'],
                'entities': str(preprocessed['entities'])
            })
    
    for filename in os.listdir(other_dir):
        if filename.endswith('.txt'):
            lang = 'es' if 'spanish' in filename.lower() else 'en'
            with open(os.path.join(other_dir, filename), 'r', encoding='utf-8') as f:
                text = f.read()
            preprocessed = preprocess_text(text, lang=lang)
            results.append({
                'filename': filename,
                'category': 'other_writing',
                'clean_text': preprocessed['clean_text'],
                'entities': str(preprocessed['entities'])
            })
    
    with open('preprocessed_texts.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'category', 'clean_text', 'entities'])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"处理完成，共生成 {len(results)} 条记录")

if __name__ == "__main__":
    main()