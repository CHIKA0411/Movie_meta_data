import pandas as pd
import re
import spacy
from transformers import pipeline
from keybert import KeyBERT
import kagglehub
import os

# Download and set up the Kaggle dataset
try:
    gufukuro_movie_scripts_corpus_path = kagglehub.dataset_download('gufukuro/movie-scripts-corpus')
except Exception as e:
    print(f"Error downloading Kaggle dataset: {e}")
    exit()

def analyze_movie_script(movie_title):
    """
    Analyzes a movie script for scenes, timing, and metadata.
    
    Args:
        movie_title (str): The title of the movie to analyze.
    
    Returns:
        pd.DataFrame: A DataFrame with scene analysis results.
    """
    # --------------------------
    # 1. Load Data
    # --------------------------
    # Load metadata
    meta = pd.read_csv(os.path.join(gufukuro_movie_scripts_corpus_path, 'movie_metadata', 'movie_meta_data.csv'))
    
    # Find the corresponding script filename
    script_row = meta[meta['title'] == movie_title]
    if script_row.empty:
        print(f"Movie '{movie_title}' not found in metadata.")
        return None

    script_id = script_row['script_id'].iloc[0]
    script_filename = f"{movie_title}_{script_id}.txt"
    script_path = os.path.join(gufukuro_movie_scripts_corpus_path, 'screenplay_data', 'data', 'raw_texts', 'raw_texts', script_filename)

    if not os.path.exists(script_path):
        print(f"Script file for '{movie_title}' not found.")
        return None
    
    with open(script_path, "r", encoding="utf-8", errors="ignore") as f:
        script = f.read()

    print(f"Analyzing script for: {movie_title}")
    
    # --------------------------
    # 2. Scene Segmentation
    # --------------------------
    scenes = re.split(r"(INT\.|EXT\.)", script)
    scenes = ["INT." + s if i > 0 else s for i, s in enumerate(scenes) if s.strip() != ""]
    
    # --------------------------
    # 3. Approximate Time Mapping
    # --------------------------
    movie_length_min = 120  # Default to 2 hours if not in metadata
    if not script_row['runtime'].isnull().iloc[0]:
        movie_length_min = script_row['runtime'].iloc[0]

    total_words = sum(len(s.split()) for s in scenes)
    
    time_segments = []
    elapsed = 0
    for scene in scenes:
        words = len(scene.split())
        duration = (words / total_words) * movie_length_min
        start = elapsed
        end = elapsed + duration
        time_segments.append((start, end, scene))
        elapsed = end
    
    # --------------------------
    # 4. Metadata Extraction
    # --------------------------
    # Load NLP models (cached for efficiency)
    try:
        nlp = spacy.load("en_core_web_sm")
        emotion_analyzer = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
        kw_model = KeyBERT()
    except Exception as e:
        print(f"Error loading NLP models: {e}")
        return None
        
    results = []
    for start, end, scene in time_segments:
        # Truncate scenes for faster processing and to fit model limits
        truncated_scene = scene[:1000]
        
        doc = nlp(truncated_scene)
        entities = list(set([ent.text for ent in doc.ents]))

        # Emotion (further truncate to 512 chars for transformer model)
        emotion = emotion_analyzer(truncated_scene[:512])[0]['label']

        # Keywords
        keywords = [kw for kw, _ in kw_model.extract_keywords(truncated_scene, top_n=3)]

        results.append({
            "start_time": f"{int(start)}:00",
            "end_time": f"{int(end)}:00",
            "entities": entities,
            "emotion": emotion,
            "keywords": keywords
        })
    
    return pd.DataFrame(results)

def main():
    """
    Main function to run the command-line interface.
    """
    print("🎬 Movie Script Analysis Tool 🎬")
    print("This tool analyzes a movie script for scene timing, entities, emotions, and keywords.")
    print("-" * 50)
    
    while True:
        user_input = input("Enter a movie title (e.g., '10 Cloverfield Lane') or 'exit' to quit: ")
        
        if user_input.lower() == 'exit':
            print("Goodbye! 👋")
            break
        
        analysis_df = analyze_movie_script(user_input.strip())
        
        if analysis_df is not None:
            print("\n--- Analysis Results ---")
            print(analysis_df.head())
            
        print("-" * 50)

if __name__ == "__main__":
    main()