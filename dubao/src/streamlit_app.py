import streamlit as st
import pandas as pd
import numpy as np
import random
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Conv1D, GlobalMaxPooling1D, Concatenate, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Cấu hình trang
st.set_page_config(
    page_title="Phân loại thư rác",
    page_icon="📧"
)

# Hàm kiểm tra chuỗi ký tự lạ
def is_weird(text):
    tokens = text.split()
    cond1 = (len(tokens) == 1 and len(text) > 10)
    non_alpha = sum(1 for c in text if not (c.isalpha() or c.isspace()))
    cond2 = (non_alpha / max(1, len(text)) > 0.5)
    return cond1 or cond2

# Hàm trích xuất Lexicon Features
def extract_lexicon_features(texts):
    """
    Trích xuất các đặc trưng từ vựng từ văn bản
    """
    features = []
    for text in texts:
        text = str(text)
        
        # Đặc trưng cơ bản
        char_count = len(text)
        word_count = len(text.split())
        
        # Đặc trưng ký tự
        uppercase_count = sum(1 for c in text if c.isupper())
        lowercase_count = sum(1 for c in text if c.islower())
        digit_count = sum(1 for c in text if c.isdigit())
        whitespace_count = sum(1 for c in text if c.isspace())
        special_char_count = sum(1 for c in text if not c.isalnum() and not c.isspace())
        
        # Tỷ lệ
        uppercase_ratio = uppercase_count / max(1, char_count)
        lowercase_ratio = lowercase_count / max(1, char_count)
        digit_ratio = digit_count / max(1, char_count)
        whitespace_ratio = whitespace_count / max(1, char_count)
        special_char_ratio = special_char_count / max(1, char_count)
        
        # Độ dài trung bình của từ
        avg_word_length = char_count / max(1, word_count)
        
        # Số câu (ước tính)
        sentence_count = len(re.split(r'[.!?]+', text))
        
        # Số dấu câu
        punctuation_count = sum(1 for c in text if c in '.,;:!?-"\'')
        
        # Kiểm tra có URL không
        has_url = 1 if re.search(r'https?://|www\.', text, re.IGNORECASE) else 0
        
        # Kiểm tra có email không
        has_email = 1 if re.search(r'\S+@\S+', text) else 0
        
        # Kiểm tra có số điện thoại không
        has_phone = 1 if re.search(r'\d{7,}', text) else 0
        
        # Số lượng từ viết hoa toàn bộ
        all_caps_words = sum(1 for word in text.split() if word.isupper() and len(word) > 1)
        
        # Kiểm tra chuỗi lạ
        is_weird_text = 1 if is_weird(text) else 0
        
        feature_vector = [
            char_count, word_count, uppercase_count, lowercase_count,
            digit_count, whitespace_count, special_char_count,
            uppercase_ratio, lowercase_ratio, digit_ratio,
            whitespace_ratio, special_char_ratio, avg_word_length,
            sentence_count, punctuation_count, has_url,
            has_email, has_phone, all_caps_words, is_weird_text
        ]
        
        features.append(feature_vector)
    
    return np.array(features)

# Cache để tránh train lại model
@st.cache_resource
def load_and_train_models():
    path = 'src/mailchuan05.csv'
    df = pd.read_csv(path, encoding='utf-8-sig')
    text_col = 'Nội_dung'
    
    # Tiền xử lý
    df_clean = (
        df.dropna(subset=[text_col, 'Nhãn'])
          .drop_duplicates(subset=[text_col, 'Nhãn'], keep='first')
    )
    
    # Chuẩn hóa nhãn
    labels = {'spam': 0, 'bình thường': 1}
    df_clean['label'] = df_clean['Nhãn'].map(labels)
    
    X = df_clean[text_col].values
    y = df_clean['label'].values
    
    # Chia dữ liệu 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Extract features
    # TF-IDF
    tfidf_vectorizer = TfidfVectorizer(lowercase=True, max_features=5000, ngram_range=(1,2))
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    
    # Bag-of-Words
    count_vectorizer = CountVectorizer(lowercase=True, max_features=5000, ngram_range=(1,2))
    X_train_bow = count_vectorizer.fit_transform(X_train)
    X_test_bow = count_vectorizer.transform(X_test)
    
    # Lexicon features
    X_train_lexicon = extract_lexicon_features(X_train)
    X_test_lexicon = extract_lexicon_features(X_test)
    
    # Chuẩn hóa lexicon features
    scaler = StandardScaler()
    X_train_lexicon_scaled = scaler.fit_transform(X_train_lexicon)
    X_test_lexicon_scaled = scaler.transform(X_test_lexicon)
    
    # Kết hợp features
    X_train_combined = hstack([X_train_tfidf, X_train_bow, X_train_lexicon_scaled])
    X_test_combined = hstack([X_test_tfidf, X_test_bow, X_test_lexicon_scaled])
    
    # Train models
    # Naive Bayes (chỉ TF-IDF)
    nb = MultinomialNB().fit(X_train_tfidf, y_train)
    nb_acc = accuracy_score(y_test, nb.predict(X_test_tfidf))
    
    # Logistic Regression (all features)
    lr = LogisticRegression(max_iter=1000).fit(X_train_combined, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test_combined))
    
    # SVC (all features)
    svc = SVC(kernel='linear', probability=True).fit(X_train_combined, y_train)
    svc_acc = accuracy_score(y_test, svc.predict(X_test_combined))
    
    # TextCNN với lexicon features
    max_vocab = 10000
    max_len = 100
    
    tokenizer = Tokenizer(num_words=max_vocab, oov_token='<UNK>')
    tokenizer.fit_on_texts(X_train)
    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_len, padding='post')
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=max_len, padding='post')
    
    # Build enhanced CNN
    inp = Input(shape=(max_len,))
    lexicon_inp = Input(shape=(20,))
    
    emb = Embedding(max_vocab, 100, input_length=max_len)(inp)
    pooled = [GlobalMaxPooling1D()(Conv1D(128, sz, activation='relu')(emb)) for sz in [3, 4, 5]]
    cnn_features = Concatenate()(pooled)
    cnn_features = Dropout(0.5)(cnn_features)
    
    combined_features = Concatenate()([cnn_features, lexicon_inp])
    combined_features = Dense(64, activation='relu')(combined_features)
    combined_features = Dropout(0.3)(combined_features)
    out = Dense(1, activation='sigmoid')(combined_features)
    
    cnn = Model([inp, lexicon_inp], out)
    cnn.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    # Train CNN
    cnn.fit(
        [X_train_seq, X_train_lexicon_scaled], y_train,
        validation_split=0.1,
        epochs=10,
        batch_size=64,
        callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
        verbose=0
    )
    
    cnn_acc = accuracy_score(y_test, (cnn.predict([X_test_seq, X_test_lexicon_scaled]).ravel() >= 0.5).astype(int))
    
    return {
        'models': {
            'nb': nb,
            'lr': lr,
            'svc': svc,
            'cnn': cnn,
            'tfidf': tfidf_vectorizer,
            'count': count_vectorizer,
            'tokenizer': tokenizer,
            'scaler': scaler
        },
        'accuracies': {
            'Naive Bayes (TF-IDF)': nb_acc,
            'Logistic Reg (All)': lr_acc,
            'SVC (All)': svc_acc,
            'TextCNN (Enhanced)': cnn_acc
        },
        'max_len': max_len
    }

# Hàm dự đoán
def predict_email(email_text, model_data):
    models = model_data['models']
    max_len = model_data['max_len']
    
    # Kiểm tra chuỗi ký tự lạ
    is_weird_text = is_weird(email_text)
    
    # Extract features
    # TF-IDF
    email_tfidf = models['tfidf'].transform([email_text])
    
    # BoW
    email_bow = models['count'].transform([email_text])
    
    # Lexicon features
    email_lexicon = extract_lexicon_features([email_text])
    email_lexicon_scaled = models['scaler'].transform(email_lexicon)
    
    # Combined features
    email_combined = hstack([email_tfidf, email_bow, email_lexicon_scaled])
    
    # Predict với các models
    nb_prob = models['nb'].predict_proba(email_tfidf)[0, 1]
    lr_prob = models['lr'].predict_proba(email_combined)[0, 1]
    svc_prob = models['svc'].predict_proba(email_combined)[0, 1]
    
    # CNN prediction
    email_seq = pad_sequences(models['tokenizer'].texts_to_sequences([email_text]), 
                             maxlen=max_len, padding='post')
    cnn_prob = models['cnn'].predict([email_seq, email_lexicon_scaled], verbose=0)[0, 0]
    
    # Ensemble
    ensemble_prob = (nb_prob + lr_prob + svc_prob + cnn_prob) / 4
    
    # Rule-based override
    if is_weird_text:
        ensemble_prediction = 'Spam'
    else:
        ensemble_prediction = 'Bình thường' if ensemble_prob >= 0.5 else 'Spam'
    
    return {
        'nb_prob': nb_prob,
        'lr_prob': lr_prob,
        'svc_prob': svc_prob,
        'cnn_prob': cnn_prob,
        'ensemble_prob': ensemble_prob,
        'prediction': ensemble_prediction,
        'is_weird': is_weird_text,
        'lexicon_features': email_lexicon[0]
    }

# Email mẫu (giữ nguyên như cũ)
sample_emails = {
    # Email Spam
    "Spam - Trúng thưởng": "Chúc mừng! Bạn đã trúng thưởng 10 triệu đồng. Click vào đây để nhận thưởng ngay!",
    "Spam - Khuyến mãi": "KHUYẾN MÃI LỚN!!! Giảm giá 90% TẤT CẢ sản phẩm. MUA NGAY!!!",
    "Spam - Vay tiền": "Vay tiền nhanh không cần thế chấp, lãi suất 0%. Liên hệ ngay!",
    "Spam - Ngân hàng giả": "Bạn có 1 tin nhắn từ ngân hàng. Tài khoản của bạn sắp hết hạn, cập nhật ngay!",
    "Spam - URL": "Click here: www.spam-site.com/win-money-12345678900000",
    
    # Email Bình thường
    "Bình thường - Báo cáo": "Em gửi anh báo cáo tuần này. Anh xem và cho em feedback nhé.",
    "Bình thường - Lịch họp": "Chào bạn, mình muốn hỏi về lịch họp ngày mai là mấy giờ vậy?",
    "Bình thường - Cảm ơn": "Cảm ơn bạn đã gửi tài liệu. Mình sẽ xem và phản hồi trong ngày hôm nay.",
    
    # Email với chuỗi lạ
    "Chuỗi lạ - URL dài": "asdfjklasdfjklasdfhttps://example.com/very/long/path/with/many/parameters?id=12345",
    "Chuỗi lạ - Base64": "SGVsbG9Xb3JsZCEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEh",
    "Chuỗi lạ - Ký tự đặc biệt": "!!!@@@@####$$$$%%%%^^^^&&&&****(((())))____++++===="
}

def analyze_email(email_text, model_data):
    """Hàm phân tích và hiển thị kết quả"""
    with st.spinner("Đang phân tích..."):
        results = predict_email(email_text, model_data)
    
    # Hiển thị email đang phân tích
    st.markdown("### Email đang phân tích:")
    st.info(email_text[:200] + "..." if len(email_text) > 200 else email_text)
    
    # Cảnh báo nếu phát hiện chuỗi ký tự lạ
    if results['is_weird']:
        st.warning("⚠️ **Cảnh báo**: Phát hiện chuỗi ký tự bất thường trong email!")
        st.info("🔍 **Hệ thống đã tự động phân loại email này là SPAM do phát hiện chuỗi ký tự lạ**")
    
    # Hiển thị kết quả
    st.markdown("### Kết quả phân loại")
    
    # Kết quả chính
    col1, col2 = st.columns([2, 3])
    with col1:
        if results['prediction'] == 'Spam':
            st.error(f"**Kết luận: {results['prediction']}**")
        else:
            st.success(f"**Kết luận: {results['prediction']}**")
    
    # Chi tiết xác suất
    st.markdown("#### Xác suất dự đoán")
    prob_cols = st.columns(5)
    
    with prob_cols[0]:
        st.metric("Naive Bayes", f"{results['nb_prob']:.2%}")
    with prob_cols[1]:
        st.metric("Logistic Reg.", f"{results['lr_prob']:.2%}")
    with prob_cols[2]:
        st.metric("SVC", f"{results['svc_prob']:.2%}")
    with prob_cols[3]:
        st.metric("TextCNN", f"{results['cnn_prob']:.2%}")
    with prob_cols[4]:
        st.metric("Ensemble", f"{results['ensemble_prob']:.2%}")
    
    # Hiển thị Lexicon Features
    with st.expander("Xem chi tiết Lexicon Features", expanded=False):
        lexicon_names = ['Số ký tự', 'Số từ', 'Chữ hoa', 'Chữ thường', 'Số', 
                        'Khoảng trắng', 'Ký tự đặc biệt', 'Tỷ lệ chữ hoa', 
                        'Tỷ lệ chữ thường', 'Tỷ lệ số', 'Tỷ lệ khoảng trắng',
                        'Tỷ lệ ký tự đặc biệt', 'Độ dài TB từ', 'Số câu',
                        'Dấu câu', 'Có URL', 'Có Email', 'Có SĐT', 
                        'Từ viết hoa', 'Chuỗi lạ']
        
        col1, col2 = st.columns(2)
        for i, (name, value) in enumerate(zip(lexicon_names, results['lexicon_features'])):
            if i < 10:
                with col1:
                    if i < 7:  # Raw counts
                        st.metric(name, f"{int(value)}")
                    else:  # Ratios
                        st.metric(name, f"{value:.2%}")
            else:
                with col2:
                    if name in ['Có URL', 'Có Email', 'Có SĐT', 'Chuỗi lạ']:
                        st.metric(name, "Có" if value == 1 else "Không")
                    elif name in ['Độ dài TB từ']:
                        st.metric(name, f"{value:.2f}")
                    else:
                        st.metric(name, f"{int(value)}")
    
    # Biểu đồ
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    models = ['Naive Bayes', 'Logistic Reg.', 'SVC', 'TextCNN', 'Ensemble']
    probs = [results['nb_prob'], results['lr_prob'], results['svc_prob'], 
             results['cnn_prob'], results['ensemble_prob']]
    colors = ['blue', 'green', 'purple', 'orange', 'red']
    
    bars = ax.bar(models, probs, color=colors, alpha=0.7)
    ax.axhline(y=0.5, color='black', linestyle='--', label='Ngưỡng (0.5)')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Xác suất là email bình thường')
    ax.set_title('So sánh xác suất dự đoán của các mô hình')
    ax.legend()
    
    for bar, prob in zip(bars, probs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
               f'{prob:.2%}', ha='center', va='bottom')
    
    st.pyplot(fig)
    plt.close()

# Main app
def main():
    st.title("Hệ thống phân loại thư rác - Enhanced Features")
    st.markdown("---")
    
    # Load models
    with st.spinner("Đang tải mô hình..."):
        model_data = load_and_train_models()
    
    # Layout chính với tabs
    tab1, tab2 = st.tabs(["Nhập email", "Email mẫu"])
    
    with tab1:
        # Text area để nhập email
        email_input = st.text_area(
            "Nội dung email:",
            height=200,
            placeholder="Nhập nội dung email cần kiểm tra...",
            key="main_input"
        )
        
        # Nút phân loại
        if st.button("Phân loại", type="primary", key="classify_main"):
            if email_input.strip():
                analyze_email(email_input, model_data)
            else:
                st.warning("Vui lòng nhập nội dung email!")
    
    with tab2:
        # Chọn email mẫu
        selected = st.selectbox("Chọn email mẫu:", options=list(sample_emails.keys()))
        st.text_area("Nội dung:", sample_emails[selected], height=150, disabled=True)
        
        if st.button("Phân loại email này", type="primary", use_container_width=True):
            analyze_email(sample_emails[selected], model_data)
    
    # Footer
    st.markdown("---")
    with st.expander("Xem thông tin chi tiết về hệ thống", expanded=False):
        st.markdown("**Các features sử dụng:**")
        st.markdown("- **TF-IDF**: 5000 features, ngram (1,2)")
        st.markdown("- **Bag-of-Words**: 5000 features, ngram (1,2)")
        st.markdown("- **Lexicon Features**: 20 đặc trưng từ vựng")
        st.markdown("")
        st.markdown("**Các mô hình:**")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("- Naive Bayes (TF-IDF only)")
            st.markdown("- Logistic Regression (All features)")
            st.markdown("- SVC (All features)")
            st.markdown("- TextCNN (Text + Lexicon)")
        with col2:
            st.markdown("**Độ chính xác:**")
            for model_name, acc in model_data['accuracies'].items():
                st.markdown(f"- {model_name}: **{acc:.2%}**")
    
    st.caption("Hệ thống phân loại email spam với TF-IDF, BoW, Lexicon Features và Rule-based")

if __name__ == "__main__":
    main()