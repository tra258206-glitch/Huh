# Huh?

**Say a sentence and hear what is left of it in a hard-of-hearing ear. Then find out what helps Grandma most: coming closer, turning the TV off, speaking louder, or speaking clearly.**

[**Try it**](https://tra258206-glitch.github.io/Huh/) (phone or computer, English and Vietnamese, nothing to install). A sample voice is ready, so you don't need a microphone to look around.

![A living room with a mint green wall. On the wall stands the sentence "Grandma, your sister is coming at six" in big red letters. Most letters have sunk below a green line, and only 18% of the sentence reaches her. Grandma sits in her chair with a hand behind her ear and asks: Huh? The speaker stands four metres away with her back turned, and the television is on.](screenshot.jpg)

## The question

["Huh?" sounds almost the same in all 31 languages](https://doi.org/10.1371/journal.pone.0078273) that researchers looked at. Anyone with a hard-of-hearing grandmother knows it well: [more than a quarter of people over 60](https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss) have a hearing loss that needs help. Most of us then say it again, louder, and it still doesn't work. **What exactly gets lost on the way to her brain, and what can the speaker do about it?**

Many apps test or train the person who can't hear well. This one trains the person who speaks. That is worth it: in a [small study](https://doi.org/10.3766/jaaa.16.3.4), listeners with hearing loss understood a speaker who had practised clear speech as well as listeners with healthy ears did.

## What you can do

1. **See and hear what gets through.** Every letter stands on a green line, the limit of her hearing. What is lost sinks below it. Press *She hears* and the letters come up one by one, at the moment you say them, only as far as they reach.
2. **Change the room.** Drag yourself closer or into the next room, turn around, switch the television off. The letters rise or sink while you move, and Grandma answers.
3. **Use your own sentence and your own voice.** Type any sentence you like; it stays in your list, on your device. Then say it normally, then louder, then slowly and clearly, and compare. The page tells you whether your S, T, K, F and H got louder too, or only your vowels.
4. **Look into her ear and her brain.** A spiral shows where in the inner ear each letter is caught and how much hearing is lost there. Below it, every word lists the other words that would have sounded the same to her.
5. **Save a picture for the family chat**, with your sentence from across the room and from right beside her.

## How it works

```mermaid
flowchart LR
  V["Your voice<br>(stays on your device)"] --> L["letters.js<br>small neural network:<br>when is each letter spoken?"]
  V --> R["ear.js<br>the room, the TV,<br>your back turned"]
  R --> H["ear.js<br>her hearing loss"]
  L --> S["How much of each<br>letter gets through"]
  H --> S
  H --> A["What it sounds like"]
  S --> G["words.js<br>which words<br>still fit?"]
```

| Step | What the page does | Where it comes from |
| --- | --- | --- |
| The voice | Your normal voice counts as everyday speech, 62 dB at one metre. A louder take is measured against it. | ANSI S3.5-1997 |
| The room | A [furnished living room](https://koreascience.kr/article/JAKO201525961552827.pdf): 50 m³ and half a second of echo. Echo in the first 50 ms helps, later echo blurs. Behind your head the high sounds are weaker, up to 26 dB. | [Barron and Lee's theory](https://www.akutek.info/Papers/MB_ConcertHall_SoundLevels.pdf); [Rennies et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9772954/); [Monson et al., 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3407162/) |
| The hearing loss | Three typical losses, or the numbers from her own hearing test. | [ISO 7029:2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC9347294/), median for women at 80; [Bisgaard et al., 2010](https://doi.org/10.1177/1084713810379609), N3 and N4 |
| How much arrives | The speech intelligibility index: in 18 frequency bands, how much of the voice stands above noise and hearing limit, weighted by how much each band matters. The page uses the same formula once more for every single letter. | ANSI S3.5-1997; the version for letters is ours |
| How it sounds | Faint sounds vanish while loud ones stay loud, and wide ear filters blur what is close together. | [Moore and Glasberg, 1993](https://doi.org/10.1121/1.407478); [Baer and Moore, 1993](https://doi.org/10.1121/1.408176) |
| Where it gets lost | The inner ear sorts sounds by pitch. The page looks for the pitch at which a healthy ear hears a letter best, and puts the letter there. | [Greenwood, 1990](https://doi.org/10.1121/1.399052) |
| What has to be guessed | Sounds that got through must agree, lost sounds may be anything just as quiet. Counted in lists of 2,700 Vietnamese syllables and 3,700 English words. | the idea of [Shipman and Zue, 1982](https://doi.org/10.1109/icassp.1982.1171902) |

**Why S goes first.** With age, [hair cells in the inner ear die](https://pmc.ncbi.nlm.nih.gov/articles/PMC7424870/), and hearing for high sounds, which are caught near the entrance of the cochlea, usually goes first. S, T, K, F and H are high and faint. Vowels, and the tones of Vietnamese, are low and strong. So she hears that you are talking, but not what you say.

**Why shouting is not the answer.** A raised voice helps to a point. But when a voice gets louder, [voiced sounds gain more than voiceless ones](https://resources.ling.su.se/hartmut/vor_abs.html), and the voiceless ones are what she misses. Speaking clearly is different: people with hearing loss understood [17 more words out of 100](https://doi.org/10.1044/jshr.2801.96).

**Why it tires her.** The brain fills the gaps with what makes sense. That [costs effort](https://pmc.ncbi.nlm.nih.gov/articles/PMC5821557/), and the effort is [missing for remembering](https://doi.org/10.1080/02724980443000151) what was said.

**The neural network** knows only one thing: which of 27 sounds it hears in every hundredth of a second. It has 75,000 numbers and runs in the page. It learned from synthetic voices only (904 English ones, a Vietnamese one, and the robot voices of espeak-ng), because a computer that speaks also knows when each sound starts and ends. The sentence is known, so nothing has to be recognised: the page finds the best way to lay the spelling along the recording, and silent letters may stay silent.

## What the model says

We let the model judge 100 everyday sentences, 50 in each language, each read by four synthetic voices. That makes 400 recordings. The speaker stands 4 metres away with her back turned, and the TV is on. How much of a sentence gets through, on average:

| What changes | Typical loss at 80 | Moderate loss | Severe loss |
| --- | --- | --- | --- |
| Nothing | 30% | 18% | 2% |
| Only turning around | 31% | 19% | 2% |
| Only the TV off | 57% | 30% | 2% |
| Only walking over to her | 50% | 34% | 8% |
| Only a raised voice | 52% | 33% | 7% |
| Shouting from there | 72% | 66% | 36% |
| Beside her, facing her, TV off | **94%** | **63%** | **16%** |
| The same with a raised voice | **96%** | **82%** | **32%** |

- **Coming closer can replace shouting.** With a moderate loss, a normal voice right beside her does nearly as much as a shout through the room. A slightly raised one does more, in 394 of the 400 recordings.
- **The best quiet step depends on her ears.** With the typical loss at 80 it is switching the TV off (in 400 of 400), with a moderate loss it is walking over (in 399 of 400).
- **With a severe loss, none of this is enough.** A better way of speaking can't replace hearing aids.
- **From across the room, words turn into a lottery.** With a moderate loss, a typical word could be any of about 44 words. Right beside her, 59% of the words fit only one.

This is a model with synthetic voices, not an experiment with patients. Louder voices use the average spectra of ANSI S3.5, in which every sound grows alike. `test.js` checks the first and the third point again with the standard voices of ANSI S3.5. Turning around also lets her see your lips, which the model can't count.

## Does it work?

| Question | Answer |
| --- | --- |
| Is the speech index right? | It gives the two published test results, 0.445 and 0.438. |
| Does Grandma answer at the right moment? | She says "Ah, I heard you!" from an index of 0.45. With that line the model agrees with the [World Health Organization](https://pmc.ncbi.nlm.nih.gov/articles/PMC7212814/) on all three losses: a normal voice, a raised voice, or a shout near the ear. |
| Does the simulated ear sound right? | Compared with the [simulator from Cambridge](https://claritychallenge.org/blog/Hearing%20loss%20simulation) on four sentences, three losses and two loudness levels: half of the 12,335 audible spots (10 ms, one band) differ by less than 1.5 dB. |
| Are the letters found at the right time? | On 160 recordings of 16 real speakers with sounds marked by hand (TIMIT sample), the right letter was showing in the middle of 88.5% of 4,815 sounds. Word edges were off by 20 ms in the middle case. |
| Also in Vietnamese? | With 66 synthetic voices that were not used for training: 83.8% of 2,605 sounds. |

`node --test test.js` runs 16 checks in two seconds.

## Limits

This is not a hearing test. The number tells how much sound arrives, not how much is understood: she also sees your face and knows you. The index was made for healthy ears. For damaged ears it is widely used, but it is too friendly, because it doesn't count the blur. Hearing losses differ even at the same age. "Louder" is only right if the phone stays where it was and doesn't even out loudness by itself. The list of words that fit is a rough model of ours, before the brain uses any context. If somebody often asks "Huh?", see a doctor or audiologist: hearing aids can do more than any trick here.

## Run it, test it, train it

```bash
python3 -m http.server          # then open http://localhost:8000
node --test test.js             # Node 22 or newer
```

How the network was made is described at the top of `train.py`.

| File | What it does |
| --- | --- |
| `index.html`, `styles.css` | the page, the room and the people in it, the fonts |
| `app.js` | recording, sinking letters, moving around |
| `ear.js` | the room, the hearing loss, the index, the sound she hears |
| `letters.js`, `weights.js` | when each letter is spoken |
| `words.js` | all texts, and the words that would sound the same |
| `mic.js` | hands the raw microphone signal to the page |
| `sample-en.mp3`, `sample-vi.mp3` | synthetic voices: the sentences of the list, and a weather forecast for the TV |
| `train.py` | speaks the training material and trains the network |
| `test.js` | the checks |

## Credits

Made for NeuroQuest, December 2026. Claude, an AI assistant by Anthropic, suggested several ideas, of which I chose this one, and made the code, the drawings, the texts and the tests.

Voices: the English ones come from [Piper](https://github.com/rhasspy/piper) with [LibriTTS-R](https://www.openslr.org/141/) (CC BY 4.0), the Vietnamese ones from [ViVút](https://github.com/toantranct/vivut-tts) (Apache 2.0). In the Vietnamese sentences, stress and melody were set word by word, partly after a reading by [Supertonic 3](https://github.com/supertone-inc/supertonic) (OpenRAIL-M). The network learned from Piper with LibriTTS-R and [VAIS-1000](https://ieee-dataport.org/documents/vais-1000-vietnamese-speech-synthesis-corpus) (both CC BY 4.0) and from espeak-ng. Word lists: [wordfreq](https://github.com/rspeer/wordfreq) (CC BY-SA 4.0) and the [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict). Values of the speech index: the R package [SII](https://github.com/cran/SII). Fonts: [Phudu](https://github.com/duongtrtype/DTPhudu) by Dương Trần, made after hand-painted Vietnamese shop signs, and [Lexend](https://www.lexend.com), both SIL Open Font License. The TIMIT sample, the voices trained on VIVOS and the Cambridge simulator were only used for measuring and are not part of this repository. Code: [MIT](LICENSE).
