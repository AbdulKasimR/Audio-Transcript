import whisper
from transformers import T5Tokenizer, T5ForConditionalGeneration
  
whisper_model = whisper.load_model("tiny")
tokenizer = T5Tokenizer.from_pretrained("t5-small")
summarizer = T5ForConditionalGeneration.from_pretrained("t5-small")

 
audio_path = "test.mp3"  


result = whisper_model.transcribe(audio_path)
text = result["text"]
print("\nTRANSCRIPT:\n", text)
 

input_text = "summarize: " + text
inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
summary_ids = summarizer.generate(inputs, max_length=80, min_length=15, num_beams=2)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print("\nSUMMARY:\n", summary)