# How does an AI actually see your drawing?

yo so basically i built a tiny neural network that lives in your browser and guesses if your 8x8 doodle is an X or an O. no libraries, no backend, no AI generated pics or sounds. just 3 files and vibes.

it's for the Hour of AI Explorables challenge (Hack Club). the whole thing is one neuron with 64 weights and it still breaks in the funniest way, which is kind of the point.

## what you actually do on the site

1. **Play** – drag on the 8x8 grid and it guesses X or O after every pixel. the % bars move live.
2. **X-ray** – see the 64 weights as a heatmap (green = votes O, red = votes X). tap pixels to flip them on/off and watch the score change. tap a weight to see its exact number.
3. **Break** – shift your drawing 2 pixels to the right and the confidence completely dies. same shape, same network, totally different answer.
4. **Train** – draw your own A and B, save at least 2 of each, hit Train and watch the weights light up while it learns. then draw something new and test your own model.

there's also a mute button (all sounds are made with the Web Audio API, zero audio files) and a reset button if you mess everything up.

## the math (it's actually simple)

the whole model is:

```
score = Σ (pixel × weight)
P(O)  = 1 / (1 + e^(-score))
```

and it learns with:

```
weight += learningRate × error × pixel
```

that's it. no layers, no matrix magic, no backprop. every lit pixel gets multiplied by its own weight and added up, then a sigmoid squashes it into a probability.

the pretrained X/O brain has **no bias**, so an empty grid is exactly 50/50. the sandbox brain has a bias because why not.

## why it's fun to break

the network never learns "what an X is". it only learns *where ink usually is*. so move the drawing a couple pixels right and suddenly it's like 80% sure it's an O. that's the entire lesson: it's not seeing, it's just adding numbers.

## try it

there's no build step, no npm install, nothing. it's literally:

- `index.html`
- `style.css`
- `app.js`

open `index.html` in a browser and it works. or if you want a local server just do:

```bash
python -m http.server 8000
```

then go to `http://localhost:8000`.

works on phone and desktop. touch and mouse both use pointer events, and fast drags draw a full line instead of leaving gaps.

## how the pretraining works

so it doesn't ship a weights file, the X/O brain is trained in your browser every time the page loads. takes like 0.1s. the steps:

- generate 120 X drawings and 120 O drawings
- make them messy on purpose: random thicker strokes and a tiny bit of pixel noise, so it's more like real hand drawings
- train for 120 epochs with learning rate going down over time (`0.06 / (1 + epoch * 0.01)`)
- weight decay `0.995` each epoch so weights don't blow up
- seeded random numbers, so everybody gets the exact same brain

your sandbox model in step 4 is trained separately with 130 epochs at lr 0.12, and it has a bias.

## sound

no mp3s or wavs. every click, tick, pop and ding is a couple of sine/triangle oscillators made on the fly. the mute setting is saved in localStorage so it stays off if you want.

## files

```
index.html   -> markup, 4 steps
style.css    -> dark flat theme, one yellow accent, responsive
app.js       -> everything: math, drawing, sound, UI
```

## known limits

- it's one neuron, so it can only draw straight-ish lines in "weight space". that's not a bug, that's the demo.
- the sandbox wants at least 2 examples of A and 2 of B before Train unlocks, max 10 per class.
- no save/export of your own model (yet). refresh and you start fresh.

## credits

made by me for Hack Club's Hour of AI Explorables. built with plain HTML, CSS and JavaScript. no frameworks were harmed.
