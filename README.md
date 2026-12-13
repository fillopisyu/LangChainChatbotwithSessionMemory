# LangChain Chatbot with Session Memory

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white)

Konuşma geçmişini hatırlayan basit bir komut satırı sohbet botu. LangChain'in `RunnableWithMessageHistory` yapısıyla her oturumun mesajlarını bellekte tutar; böylece model önceki mesajlara atıfta bulunabilir. Cevaplar akış (stream) olarak ekrana yazılır.

## Kurulum

```bash
git clone https://github.com/fillopisyu/LangChainChatbotwithSessionMemory.git
cd LangChainChatbotwithSessionMemory
pip install -r requirements.txt
```

Proje klasöründe bir `.env` dosyası oluşturun:

```
OPENAI_API_KEY=
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=simple_chatbot
```

## Çalıştırma

```bash
python main.py
```

`>` işaretinden sonra mesajınızı yazın. Geçmiş, program açık kaldığı sürece bellekte tutulur.
