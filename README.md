# Auto-Translade-video

Tu dong long tieng video YouTube / TikTok / Douyin / file local sang tieng Viet, giu lai nhac nen va hieu ung am thanh goc.

## Pipeline

```text
URL/file -> Download -> Extract audio -> (Demucs tach BGM)
        -> ASR (faster-whisper local hoac Azure Speech)
        -> Dich transcript (tu dong bang Gemini neu co key, hoac dan tay)
        -> TTS (LucyLab cho VI, Azure cho JP)
        -> Khop timeline -> Mix voi BGM -> Ghep vao video
```

## Yeu cau

- Python 3.10+
- `ffmpeg` trong PATH
- Tai khoan LucyLab neu long tieng Viet
- Azure Speech chi bat buoc neu dung `ASR_PROVIDER=azure` hoac TTS tieng Nhat
- Gemini API key la tuy chon. Neu co `GOOGLE_API_KEY`, pipeline co the tu dong dich transcript sang `transcript_vi.json`
- Mac dinh repo dang dung `gemini-1.5-flash` cho transcript, metadata va cac buoc Gemini khac neu ban khong override trong `.env`

```bash
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
```

## Workflow dich transcript

Buoc dich transcript co 2 che do:

- Neu co `GOOGLE_API_KEY`: pipeline se tu dong goi Gemini de tao `transcript_vi.json`
- Neu khong co key, hoac Gemini loi: pipeline dung lai va tao `TRANSLATE_PENDING.txt` de ban dan tay

1. Chay phase 1:

```bash
python pipeline_vi.py --file input/video.mp4 --source-lang zh --voice male --bg-mode duck
```

2. Neu Gemini auto translate da bat, pipeline se tu tao `transcript_vi.json`.

3. Neu can lam tay, mo `transcript_original.json`, dich thanh `transcript_vi.json`.

4. Neu muon, bo sung them cac field de TTS doc tu nhien hon ngay trong cung file:

- `text_vi`: ban dich de lam subtitle
- `text_tts`: ban toi uu de doc TTS
- `style`: `narration | hook | question | punchline | warning | explanation`
- `energy`: so tu `0.0` den `1.0`

5. Resume pipeline:

```bash
python pipeline_vi.py --resume "output/VN/20260614135436_vi" --file input/video.mp4 --voice male --bg-mode duck
```

Khi resume:

- TTS uu tien dung `text_tts` neu co
- Neu khong co `text_tts` thi fallback ve `text_vi`
- Neu co `style` thi pipeline tu suy ra toc do TTS theo bang mapping co dinh
- Subtitle `transcript_vi.srt` uu tien dung `text_vi`, chi fallback `text_tts` neu thieu

### Style -> speed

```text
hook        -> 1.05x
narration   -> 1.00x
explanation -> 0.98x
question    -> 0.95x
warning     -> 0.92x
punchline   -> 0.90x
```

Muc tieu:

- Hook nhanh hon de thu hut ngay dau cau
- Question cham hon mot chut de tao cam giac dat van de
- Punchline cham hon de nhan y
- Warning cham hon de nghe ro hon
- Narration giu nhip tu nhien
- Transcript cu khong co `style` van mac dinh `narration -> 1.00x`

## AI Director tuy chon

`src/ai_director.py` hien dang la ban rule-based de bo sung `text_tts`, `style`, `energy` ngay trong `transcript_vi.json`.

Chay:

```bash
python tools/run_ai_director.py output/VN/20260614135436_vi
```

Lenh nay doc `transcript_vi.json`, them / cap nhat:

- `text_tts`
- `style`
- `energy`
- `pause_before`
- `pause_after`
- `note`

roi ghi de tro lai chinh `transcript_vi.json`.

## Su dung

### Long tieng Viet

```bash
python pipeline_vi.py --url "https://youtube.com/watch?v=..." --source-lang zh --voice male
python pipeline_vi.py --file input/video.mp4 --source-lang zh --voice male
python pipeline_vi.py --file input/video.mp4 --source-lang zh --voice female --bg-mode duck
python pipeline_vi.py --file input/video.mp4 --source-lang zh --voice male --bg-mode none
```

Neu da co `GOOGLE_API_KEY`, lenh tren se thu auto translate transcript bang Gemini theo prompt co dinh roi moi chay tiep.
Neu Gemini that bai, pipeline se roi ve workflow `TRANSLATE_PENDING.txt` nhu cu.

### Resume

```bash
python pipeline_vi.py --resume "output/VN/20260614135436_vi" --file input/video.mp4 --voice male --bg-mode duck
```

### Web local

```bash
python app.py
```

Hoac:

```bash
uvicorn app:app --reload
```

## Cau truc output

```text
output/VN/20260614135436_vi/
|-- <video_id>.mp4
|-- original_audio.wav
|-- no_vocals.wav
|-- vocals.wav
|-- transcript_original.json
|-- transcript_original.srt
|-- TRANSLATE_PENDING.txt
|-- transcript_vi.json
|-- transcript_vi.srt
|-- segments/
|-- segments_fit/
|-- audio_vi_full.wav
`-- dubbed_video.mp4
```

## Tinh nang

- Download video qua yt-dlp va fallback Douyin
- ASR faster-whisper local hoac Azure Speech
- LucyLab TTS cho tieng Viet
- Duck / Demucs / none cho background audio
- Resume tu work dir
- `text_tts` / `style` / `energy` ho tro doc tu nhien hon ma van giu workflow cu
- `style` tu dong map sang toc do TTS co dinh, khong can AI tra ve field `speed`
- Timeline fit uu tien chat luong nghe tu nhien hon viec ep khop tuyet doi

## License

MIT
