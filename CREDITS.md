# Sources and audio terms

## The Spheres

[The Spheres Dataset](https://doi.org/10.5281/zenodo.17347681), by Jaime Garcia-Martinez, David Diaz-Guerra, John Anderson, Ricardo Falcón Pérez, Pablo Cabañas-Molero, Tuomas Virtanen, Julio José Carabias Orti and Pedro Vera-Candeas. Performed by the Colibrì Ensemble at The Spheres recording studio. See the [dataset paper](https://arxiv.org/abs/2511.21247) and [Zenodo record](https://zenodo.org/records/17347681).

The Tchaikovsky excerpts in [t0810](samples/t0810), [t0960](samples/t0960) and [t1320](samples/t1320) are provided under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/), the license of the source dataset. This applies to the adapted audio in those folders. Changes include excerpting, additive stereo remixing, selective muting, model-based attenuation, difference signals, shared gain and FLAC encoding. Credit the original creators and identify further changes when sharing adaptations. Mozart supplies held-out measurements only.

## Brahms

Johannes Brahms, Symphony No. 2 in D major, Op. 73, I. Allegro non troppo, performed by Musopen Symphony. The [Wikimedia Commons FLAC record](https://commons.wikimedia.org/wiki/File:Brahms_-_Symphony_No._2_in_D_major,_Op._73_-_I._Allegro_non_troppo_(Musopen_Symphony).flac) identifies the recording as public domain. The four Brahms sample folders contain excerpts, estimates, subtraction renders and differences. The rest comparisons also include a score-controlled bypass. No claim of ownership is made over the source performance.

Timing notes were checked against a local first-movement MusicXML score with 531 numbered measures and both A clarinets on P3. The score file is not distributed. Its SHA-256 is `ece69f2a6cd791257e22e05fb2efcbc666bc89d7f308fa0b09b425fa29d1e45f`. The supplied timing anchors are sufficient to rerun the case study.

## Estimator

- J. Garcia-Martinez et al., [SynthSOD: Developing an Heterogeneous Dataset for Orchestra Music Source Separation](https://github.com/repertorium/SynthSOD-Baseline), IEEE Open Journal of Signal Processing, 2025. This study uses the [released SynthSOD woodwinds weights](https://github.com/repertorium/SynthSOD-Baseline/releases/tag/pretrained-models). The upstream training and evaluation repository lists AGPL-3.0. Its training code and model archive are not bundled.
- R. Sawata, S. Uhlich, S. Takahashi and Y. Mitsufuji, [All for One and One for All: Improving Music Separation by Bridging Networks](https://arxiv.org/abs/2010.04228), ICASSP 2021. The [Asteroid X-UMX architecture](https://github.com/asteroid-team/asteroid/blob/master/asteroid/models/x_umx.py) defines the feature and recurrent bridges. This project includes an inference-only PyTorch adapter for one output and a shared stereo mask.
