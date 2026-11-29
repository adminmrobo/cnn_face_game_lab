**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 얼굴 알아맞히기 게임 — 20챕터로 배우는 CNN

AI 연구실 해설 · CNN 특집 · 비전공자용

**바로 보기:** 1편 https://adminmrobo.github.io/cnn_face_game_lab/ · 2편 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · 3D 숫자 지도 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

가림막 뒤에 하루, 시아, 모아 중 한 사람이 서 있습니다. 박사, 초파리 연구원, 주판봇이 이어달리기로 얼굴을 맞힙니다. 20챕터를 차례로 따라가면 이미지 인식 AI인 CNN(합성곱 신경망)의 공식 열 개가 모두 풀립니다. 코드와 수식을 몰라도 버튼만 눌러 따라갈 수 있습니다.

## 언어

이 시리즈는 한국어 원본과 외국어판 6개로 볼 수 있다.

- 고르는 방법: 화면 최상단 메뉴의 🌐 언어 선택 상자나 오른쪽 아래 🌐 배너에서 고른다. 고른 언어는 브라우저에 기억된다.
- 자동 전환: 한국어 페이지에 처음 들어오면, 브라우저 언어가 지원 언어일 때 그 언어판으로 옮겨 간다. 번역판 주소로 들어오면 그대로 연다.
- 주소 끝에 `?lang=en`처럼 붙이면 그 언어로 바로 연다.
- 언어판 파일은 `이름.언어코드.html` 꼴이다.

<!-- i18n:langtable -->
| 언어 | 파일 이름 | 바로 보기 |
|---|---|---|
| 한국어 | `index.html` | [바로 보기](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [바로 보기](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [바로 보기](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [바로 보기](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [바로 보기](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [바로 보기](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [바로 보기](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 구성

| 파트 | 챕터 | 내용 |
|---|---|---|
| 얼굴은 숫자판 | 1~2 | 8×8 도트 얼굴, 통째 비교가 깨지는 이유 |
| 박사의 돋보기 | 3~8 | 합성곱, 필터, 출력 크기, 패딩, 스트라이드, ReLU |
| 초파리의 요약 | 9~12 | 최대·평균 풀링, 밀림에 견디기, 채널 |
| 전달 요원의 줄 서기 | 13~14 | 펼치기, 완전연결층 |
| 주판봇의 확률 | 15~17 | 소프트맥스, 교차 엔트로피 손실, 경사 하강 |
| 한 판 돌리기 | 18~20 | 파라미터 수, 전체 흐름, 한계 |

그 밖에 「CNN은 어디에 쓰나」(분류·탐지·분할·전이 학습), 대결(가운데 얼굴만 배우고 한 칸 밀린 얼굴 맞히기), 도감(LeNet-5·AlexNet·VGG·ResNet), 지식 색인, 온톨로지·서지 꾸러미가 있습니다.

## 2편 — 얼굴 찾기 게임 (21~26챕터)

| 파트 | 챕터 | 내용 |
|---|---|---|
| 찾기 | 21~24 | 창 하나로 묻기, 창 밀기, 겹친 비율(IoU)과 겹친 상자 정리(NMS), 맞힘·놓침·헛짚음 |
| 칠하기 | 25 | 종류별 칠하기와 하나하나 칠하기 (의미 분할 · 개체 분할) |
| 빌려 쓰기 | 26 | 1편의 돋보기를 가져와 새 식구 후보 배우기 (전이 학습 · 특징 추출) |

대결은 "창을 한 칸씩 밀까, 세 칸씩 건너뛸까"입니다.

## 3D 실험판 — 숫자 지도 (`digitmap/`)

1편은 "글자 맞히기와 얼굴 맞히기는 크게 다르지 않다"에서 시작합니다. 손글씨 숫자도 얼굴도 8×8칸, 숫자 64개이기 때문입니다. 3D 실험판은 그 손글씨 숫자를 숫자 2개로 줄였다가 다시 그리게 한 결과를 돌려 보는 화면입니다.

- 자료: UCI 손글씨 숫자 모음(8×8칸, 1,797장). 1,257장으로 학습, 나머지 540장을 바닥에 그림.
- 모형: 64 → 64 → 2 → 64 → 64 오토인코더, 3,000번 학습. 정답(라벨)은 학습에 쓰지 않음.
- 이웃 5개 다수결로 글자 맞히기: 오토인코더 79.1%, 주성분 분석 59.6% (이 저장소의 `digitmap/train.py`로 직접 계산한 값. 자료 나누기와 시작값에 따라 달라짐).
- 할 수 있는 것: 학습 0번 → 3,000번 재생, 색 끄기, 틀린 점만 보기, 점을 눌러 원본과 다시 그린 그림 비교, 빈 바닥을 눌러 그 자리의 글자 상상하기, 8×8칸에 직접 써서 지도에 올리기.

## 읽을 때 알아 둘 점

- 도트 얼굴, 돋보기 숫자, 정확도·확률은 모두 페이지 안에서 계산한 **설명용 모형**의 값입니다. 실제 얼굴 데이터가 아닙니다.
- 대결의 승패는 "가운데 얼굴만 보고 배웠을 때"의 결과입니다. 조건을 바꾼 결과도 대결 아래에 적었습니다.
- 1편의 고양이·강아지·거리 그림과 거리 색칠판은 AI로 만든 이미지입니다(실제 사진 아님). 페이지에 내장했고 `img/`에 사본이 있습니다.
- 표지와 파트 머리의 게임 화면은 코드로 그린 것입니다(액자 모니터 + 캐릭터 표정). 같은 콘셉트의 픽셀아트 그림 지시문은 `docs/SCENES_game_screens.md`에 있습니다. 로봇은 주판봇만 씁니다.

## 파일

| 파일 | 내용 |
|---|---|
| `index.html` | 1편 해설 페이지 (단일 파일, 외부 라이브러리 없음) |
| `part2.html` | 2편 해설 페이지 (단일 파일) |
| `digitmap/index.html` | 3D 실험판 「숫자 지도」 (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | 실험판 자료와, 그 자료를 다시 만드는 학습 스크립트 |
| `chars3d/lab3d.js` | 3D 캐릭터 모듈 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 이미지 제작 명세서 (1편 · 2편) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 표지 그림 지시문 (1편 · 2편) |
| `docs/SCENES_game_screens.md` | 게임 화면 장면 그림 지시문 묶음 (표지 2 + 파트 머리 9) |
| `cover_manifest.json` | 표지·온톨로지·언어 현황 (현황판 연결) |
| `KG_new_ids.json` | 시리즈 등록부에 더할 새 개념 ID |

## 저자와 권리

글 · 안상선 ((주)M-Robo 대표) · https://adminmrobo.github.io/who_am_i/who_am_i.html

캐릭터 이름·설정·그림 © 안상선. 허락 없이 사용할 수 없습니다.

---

<a id="en"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="zh"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="ja"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="uz"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="ru"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="vi"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.

---

<a id="en"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="en"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="zh"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="ja"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="uz"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="ru"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="vi"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.

---

<a id="zh"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="en"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="zh"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="ja"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="uz"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="ru"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="vi"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.

---

<a id="ja"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="en"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="zh"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="ja"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="uz"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="ru"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="vi"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.

---

<a id="uz"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="en"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="zh"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="ja"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="uz"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="ru"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="vi"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.

---

<a id="ru"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="en"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="zh"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="ja"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="uz"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="ru"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="vi"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.

---

<a id="vi"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.

---

<a id="en"></a>

# Face Guessing Game — learning CNNs in 20 chapters

AI Lab Explainer · CNN Special · for non-specialists

**Start here:** Part 1 https://adminmrobo.github.io/cnn_face_game_lab/index.en.html · Part 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.en.html · 3D number map https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Behind a screen stands one of Haru, Sia, or Moa. The Doctor, the Fruit Fly Researcher, and AbaBot take turns relay-guessing the face. Following Chapters 1–20 in order unlocks ten key ideas of CNN (convolutional neural network), the image-recognition AI. You can follow along with just button presses, no code or formulas needed.

## Language

This series is available in the original Korean and six translated editions.

- How to choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Auto-switch: on your first visit to the Korean page, if your browser language is supported, you'll be moved to that language edition. Opening a translated address keeps you there.
- Add `?lang=en` to the end of the address to open it directly in that language.
- Translated files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | Open |
|---|---|---|
| 한국어 | `index.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Open](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Contents

| Part | Chapter | Content |
|---|---|---|
| Faces are number boards | 1~2 | 8×8 dot faces, why comparing whole images breaks down |
| The Doctor's magnifier | 3~8 | Convolution, filters, output size, padding, stride, ReLU |
| The Fruit Fly's summary | 9~12 | Max and average pooling, tolerance to shifts, channels |
| The courier's lineup | 13~14 | Flattening, fully connected layers |
| AbaBot's probabilities | 15~17 | Softmax, cross-entropy loss, gradient descent |
| Running one full round | 18~20 | Parameter count, the full pipeline, limitations |

There is also "Where CNNs are used" (classification, detection, segmentation, transfer learning), the showdown (learning only the center face and identifying a face shifted by one cell), the atlas (LeNet-5, AlexNet, VGG, ResNet), the knowledge index, and the ontology and bibliography package.

## Part 2 — Face-Finding Game (Chapters 21–26)

| Part | Chapter | Content |
|---|---|---|
| Detection | 21~24 | Asking with a single window, sliding windows, intersection over union (IoU) and overlap cleanup (NMS), hits, misses, and false alarms |
| Coloring | 25 | Coloring by kind and coloring each one (semantic segmentation · instance segmentation) |
| Borrowing | 26 | Bringing the magnifier from Part 1 to learn new-role candidates (transfer learning · feature extraction) |

The showdown is "slide the window one cell at a time, or skip three cells?"

## 3D experiment — number map (`digitmap/`)

Part 1 starts with "recognizing handwritten digits is not so different from recognizing faces." Handwritten digits and faces are both 8×8 cells, 64 numbers. The 3D experiment squeezes those handwritten digits into two numbers and then redraws them from there, letting you explore the result.

- Data: UCI handwritten digit collection (8×8 cells, 1,797 images). Trained on 1,257; the other 540 were only drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained for 3,000 iterations. Labels (answers) were not used in training.
- Digit recognition by majority vote over 5 neighbors: autoencoder 79.1%, principal component analysis 59.6% (values computed directly with `digitmap/train.py` in this repository; they vary with the data split and random start).
- What you can do: replay from iteration 0 to 3,000, turn off color, look only at the wrong spots, tap a dot to compare the original with the redrawn one, tap an empty floor spot to imagine the digit there, or write on the 8×8 grid and place it on the map.

## Things to keep in mind

- The dot faces, magnifier numbers, and accuracies/probabilities are all values from an **illustrative model** calculated on this page. They are not real face data.
- The showdown results are for "learning only from the center face." Results under changed conditions are listed below the showdown.
- The cat, dog, and street illustrations and the color board in Part 1 are AI-generated images (not real photos). They are embedded in the page, and copies are in `img/`.
- The game-screen illustrations on the cover and part headers are drawn in code (a framed monitor + character expressions). The pixel-art image directions for the same concept are in `docs/SCENES_game_screens.md`. Only AbaBot appears as a robot.

## Files

| Files | Content |
|---|---|
| `index.html` | Part 1 explanation page (single file, no external libraries) |
| `part2.html` | Part 2 explanation page (single file) |
| `digitmap/index.html` | 3D experiment "Number Map" (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Experiment data, and the training script that regenerates it |
| `chars3d/lab3d.js` | 3D character module |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Image production specifications (Part 1 · Part 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Cover image directions (Part 1 · Part 2) |
| `docs/SCENES_game_screens.md` | Game-screen scene image direction bundle (2 covers + 9 part headers) |
| `cover_manifest.json` | Cover, ontology, and language status (linked to the status board) |
| `KG_new_ids.json` | New concept IDs to add to the series registry |

## Author and rights

Written by Ahn Sangsun (CEO, M-Robo Inc.) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Character names, settings, and illustrations © Ahn Sangsun. Not for use without permission.

---

<a id="zh"></a>

# 猜脸游戏 — 用20章学习CNN

AI 实验室解说 · CNN 特辑 · 非专业读者版

**直接访问：** 第1篇 https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html · 第2篇 https://adminmrobo.github.io/cnn_face_game_lab/part2.zh.html · 3D 数字地图 https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

遮挡板后站着 Haru、Sena、Moa 中的一人。博士、果蝇研究员、算盘宝接力猜出这张脸。按照20章依次走下来，就能学完图像识别 AI——CNN（卷积神经网络）的十个要点。不懂代码和公式，也能只靠按按钮跟上。

## 语言

本系列可以用韩文原版和6种外语版阅读。

- 选择方法：点击页面顶部菜单的 🌐 语言选择框，或右下角的 🌐 横幅进行选择。所选语言会保存在浏览器中。
- 自动切换：第一次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到该语言版本。通过译文地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，即可直接以该语言打开。
- 语言版文件名格式为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接访问 |
|---|---|---|
| 한국어 | `index.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接访问](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 结构

| 部分 | 章节 | 内容 |
|---|---|---|
| 脸是数字表 | 1~2 | 8×8 点阵脸，整体比较为何会失效 |
| 博士的放大镜 | 3~8 | 卷积、滤波器、输出尺寸、填充、步幅、ReLU |
| 果蝇的摘要 | 9~12 | 最大/平均池化，对位移的鲁棒性，通道 |
| 传递员的排队 | 13~14 | 展平，全连接层 |
| 算盘宝的概率 | 15~17 | Softmax，交叉熵损失，梯度下降 |
| 跑一局 | 18~20 | 参数数量，整体流程，局限 |

此外还有「CNN 用在哪里」（分类、检测、分割、迁移学习）、对决（只学中间的脸，猜错位一格的脸）、图鉴（LeNet-5·AlexNet·VGG·ResNet）、知识索引，以及本体·文献包。

## 第2篇 — 找脸游戏（第21至26章）

| 部分 | 章节 | 内容 |
|---|---|---|
| 查找 | 21~24 | 用一个窗口提问，滑动窗口，重叠比例（IoU）与重叠框整理（NMS），命中·漏报·误报 |
| 涂色 | 25 | 按类别涂色与逐个涂色（语义分割 · 实例分割） |
| 借用 | 26 | 借来第1篇的放大镜，学习新成员的候选（迁移学习 · 特征提取） |

对决是"窗口每次移动一格，还是每次跳三格？"。

## 3D 实验版 — 数字地图（`digitmap/`）

第1篇从"猜手写字和猜脸没有太大区别"开始。因为手写数字和脸都是 8×8 格、64 个数字。3D 实验版则是把那些手写数字压缩成 2 个数字，再重新画出来，让你观察这一结果。

- Data: UCI handwritten digits (8×8 cells, 1,797 images). Trained on 1,257; the remaining 540 are drawn on the floor.
- Model: 64 → 64 → 2 → 64 → 64 autoencoder, trained 3,000 times. The labels (answers) are not used for training.
- 用 5 个邻居多数表决猜数字：自编码器 79.1%，主成分分析 59.6%（用本仓库 `digitmap/train.py` 直接计算的数值。会随数据划分和初始值而变化）。
- What you can do: replay training from 0 to 3,000, turn off colour, view only the wrong cases, tap a dot to compare the original with the redrawn picture, tap an empty floor spot to imagine the digit there, and draw your own in the 8×8 grid to place it on the map.

## 阅读时须知

- 点阵脸、放大镜数字、准确率与概率，都是本页内计算出的**说明用模型**的数值。并非真实人脸数据。
- 对决的胜负是"只学了中间的脸"时的结果。改变条件后的结果也写在对决下方。
- 第1篇中的猫、狗、街道图片与街道上色板是 AI 生成的图像（并非实际照片）。已嵌入页面，`img/` 中也有副本。
- 封面与各部分开头的游戏画面是用代码绘制的（显示器框 + 角色表情）。同一概念的像素风画面绘制说明见 `docs/SCENES_game_screens.md`。机器人只使用算盘宝。

## 文件

| 文件 | 内容 |
|---|---|
| `index.html` | 第1篇解说页面（单文件，无外部库） |
| `part2.html` | 第2篇解说页面（单文件） |
| `digitmap/index.html` | 3D 实验版「数字地图」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 实验版数据，以及重新生成该数据的训练脚本 |
| `chars3d/lab3d.js` | 3D 角色模块 |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 图像制作说明书（第1篇 · 第2篇） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 封面图绘制说明（第1篇 · 第2篇） |
| `docs/SCENES_game_screens.md` | 游戏画面场景绘制说明合集（封面 2 + 各部分开头 9） |
| `cover_manifest.json` | 封面·本体·语言现状（连接现状板） |
| `KG_new_ids.json` | 要加入系列登记册的新概念 ID |

## 作者与权利

文字 · 安相善（M-Robo 公司 CEO）· https://adminmrobo.github.io/who_am_i/who_am_i.html

角色名称、设定与画作 © 安相善。未经许可不得使用。

---

<a id="ja"></a>

# 顔当てゲーム — 20章で学ぶCNN

AI研究室 解説 · CNN特集 · 非専門家向け

**すぐ見る:** 1編 https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html · 2編 https://adminmrobo.github.io/cnn_face_game_lab/part2.ja.html · 3D数字マップ https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

衝立の裏に、ハル、シア、モアのうち一人が立っています。博士、ショウジョウバエ研究員、アバボットがリレーで顔を当てます。20章を順に追えば、画像認識AIであるCNN（畳み込みニューラルネットワーク）の基本の十の仕組みがすべてわかります。コードや数式を知らなくても、ボタンを押しながら追えます。

## 言語

このシリーズは韓国語の原本と、外国語版六つで読めます。

- 選び方：画面最上部のメニューの 🌐 言語選択ボックス、または右下の 🌐 バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語なら、その言語版へ移ります。翻訳版のアドレスで来た場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語ですぐ開きます。
- 言語版ファイルは `名前.言語コード.html` の形です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | すぐ見る |
|---|---|---|
| 한국어 | `index.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [すぐ見る](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 構成

| パート | 章 | 内容 |
|---|---|---|
| 顔は数字の盤 | 1~2 | 8×8ドット顔、丸ごと比べが崩れる理由 |
| 博士の虫眼鏡 | 3~8 | 畳み込み、フィルタ、出力サイズ、パディング、ストライド、ReLU |
| ショウジョウバエの要約 | 9~12 | 最大・平均プーリング、ずれへの強さ、チャンネル |
| 伝達係の列並べ | 13~14 | 平坦化、全結合層 |
| アバボットの確率 | 15~17 | ソフトマックス、交差エントロピー損失、勾配降下 |
| 一判回してみる | 18~20 | パラメータ数、全体の流れ、限界 |

ほかに「CNNはどこに使うか」（分類・検出・セグメンテーション・転移学習）、対決（中央の顔だけ学んで一マスずれた顔を当てる）、図鑑（LeNet-5・AlexNet・VGG・ResNet）、知識索引、オントロジー・書誌パッケージがあります。

## 2編 — 顔探しゲーム（21〜26章）

| パート | 章 | 内容 |
|---|---|---|
| 探す | 21~24 | 窓一つで問う、窓を動かす、重なりの割合（IoU）と重なった箱の整理（NMS）、当たり・見落とし・空振り |
| 塗る | 25 | 種類ごとの塗りと一人ずつの塗り（意味セグメンテーション · インスタンスセグメンテーション） |
| 借りて使う | 26 | 1編の虫眼鏡を持ってきて新しい仲間の候補を学ぶ（転移学習 · 特徴抽出） |

対決は「窓を一マスずつ動かすか、三マスずつ飛ばすか」です。

## 3D実験盤 — 数字マップ（`digitmap/`）

1編は「文字当てと顔当てはそれほど違わない」から始まります。手書き数字も顔も8×8マス、数字64個だからです。3D実験盤は、その手書き数字を数字二つに縮めてから、また描き直させた結果を回して見る画面です。

- 資料：UCI手書き数字集（8×8マス、1,797枚）。1,257枚で学習し、残りの540枚を床に描いています。
- モデル：64 → 64 → 2 → 64 → 64 のオートエンコーダ、3,000回学習。正解（ラベル）は学習に使っていません。
- 近傍5個の多数決で文字を当てた場合：オートエンコーダ 79.1%、主成分分析 59.6%（このリポジトリの `digitmap/train.py` で直接計算した値。資料の分け方や初期値によって変わります）。
- できること：学習0回 → 3,000回の再生、色の消灯、間違いだけを見る、点を押して元の絵と描き直した絵を比べる、空いた床を押してその場所の文字を想像させる、8×8マスに直接書いて地図に載せる。

## 読むときの注意

- ドット顔、虫眼鏡の数字、正解率・確率は、すべてこのページ内で計算した**説明用モデル**の値です。実際の顔データではありません。
- 対決の勝敗は「中央の顔だけを見て学んだとき」の結果です。条件を変えた結果も対決の下に書きました。
- 1編の猫・犬・通りの絵とピクセル塗り盤はAIで作った画像です（実際の写真ではありません）。ページに組み込み、`img/`に複製があります。
- 表紙とパートの見出しのゲーム画面はコードで描いたものです（額縁モニター＋キャラクターの表情）。同じコンセプトのピクセルアート絵の指示文は `docs/SCENES_game_screens.md` にあります。ロボットはアバボットだけを使います。

## ファイル

| ファイル | 内容 |
|---|---|
| `index.html` | 1編の解説ページ（単一ファイル、外部ライブラリなし） |
| `part2.html` | 2編の解説ページ（単一ファイル） |
| `digitmap/index.html` | 3D実験盤「数字マップ」（three.js） |
| `digitmap/data.js` · `digitmap/train.py` | 実験盤の資料と、その資料を作り直す学習スクリプト |
| `chars3d/lab3d.js` | 3Dキャラクターのモジュール |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | 画像制作仕様書（1編・2編） |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | 表紙の絵の指示文（1編・2編） |
| `docs/SCENES_game_screens.md` | ゲーム画面の場面絵の指示文セット（表紙2＋パート見出し9） |
| `cover_manifest.json` | 表紙・オントロジー・言語の現況（現況板への連絡） |
| `KG_new_ids.json` | シリーズ登録簿に追加する新しい概念ID |

## 著者と権利

文 · 安尚善（(株)M-Robo 代表） · https://adminmrobo.github.io/who_am_i/who_am_i.html

キャラクター名・設定・絵 © 安相善。無断使用はできません。

---

<a id="uz"></a>

# Yuz topish o'yini — 20 bobda CNN o'rganish

AI laboratoriyasi tushuntirishlari · CNN maxsus loyihasi · noyob mutaxassislar uchun

**Tez ko'rish:** 1-qism https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html · 2-qism https://adminmrobo.github.io/cnn_face_game_lab/part2.uz.html · 3D raqamlar xaritasi https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

To'siq orqasida Haru, Sia yoki Moa dan biri turibdi. Doktor, meva pashshasi tadqiqotchisi va AbaBot navbatma-navbat yuzni topadi. 20 bob ketma-ket kuzatilsa, tasvirni taniydigan AI — CNN (konvolyutsion neyron tarmoq) ning o'nta asosiy g'oyasi ochiladi. Kod va formulalarni bilmasangiz ham, tugmalarni bosib kuzatish mumkin.

## Til

Bu seriyani koreys asl nusxasi va 6 ta chet tilidagi nashrda o'qish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki pastki o'ng burchakdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o'tish: koreyscha sahifaga birinchi marta kirganda, brauzer tili qo'llab-quvvatlanadigan bo'lsa, o'sha tildagi nashrga o'tiladi. Tarjima manzili bilan kirilsa, o'sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo'shsangiz, o'sha tilda to'g'ridan-to'g'ri ochiladi.
- Til fayllari `nom.tilkodi.html` ko'rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Tez ko'rish |
|---|---|---|
| 한국어 | `index.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Tez ko'rish](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Tuzilishi

| Qism | Bob | Mazmun |
|---|---|---|
| Yuz — raqamlar taxtasi | 1~2 | 8×8 nuqtali yuz, butun solishtirish nega buziladi |
| Doktorning lupasi | 3~8 | Konvolyutsiya, filtr, chiqish o'lchami, to'ldirish, qadam, ReLU |
| Meva pashshasining xulosasi | 9~12 | Maksimal va o'rtacha pooling, siljishga chidamlilik, kanal |
| Yetkazuvchi xodimning navbati | 13~14 | Yoyish, to'liq bog'langan qatlam |
| AbaBotning ehtimollari | 15~17 | Softmax, kross-entropiya yo'qotish, gradient tushishi |
| Bitta raundni aylantirish | 18~20 | Parametrlar soni, umumiy oqim, cheklovlar |

Bundan tashqari: «CNN qayerda ishlatiladi» (tasniflash, aniqlash, segmentatsiya, transfer o'rganish), bellashuv (faqat markazdagi yuzni o'rganib, bir katakka siljigan yuzni topish), katalog (LeNet-5, AlexNet, VGG, ResNet), bilimlar indeksi, ontologiya va bibliografiya to'plami.

## 2-qism — Yuz topish o'yini (21–26-boblar)

| Qism | Bob | Mazmun |
|---|---|---|
| Topish | 21~24 | Bitta deraza bilan so'rash, derazani surish, ustma-ust nisbat (IoU) va ustma-ust quti tozalash (NMS), to'g'ri topish · o'tkazib yuborish · noto'g'ri topish |
| Bo'yash | 25 | Sinf bo'yicha bo'yash va har biri bo'yash (semantik segmentatsiya · instansiya segmentatsiyasi) |
| Qarz olish | 26 | 1-qismdagi lupani olib, yangi a'zo nomzodlarini o'rganish (transfer o'rganish · xususiyat ajratib olish) |

Bellashuv: "derazani bir katakdan suramizmi yoki uch katakdan sakraymizmi".

## 3D tajriba taxtasi — raqamlar xaritasi (`digitmap/`)

1-qism "harf topish va yuz topish unchalik farq qilmaydi" degan savoldan boshlanadi. Qo'lda yozilgan raqamlar ham, yuzlar ham 8×8 katak, ya'ni 64 ta raqamdan iborat. 3D tajriba taxtasi o'sha qo'lda yozilgan raqamlarni 2 ta raqamga siqib, yana qayta chizdirish natijasini ko'rsatadi.

- Manba: UCI qoʻlyozma raqamlar toʻplami (8×8 katak, 1 797 rasm). 1 257 ta rasm bilan oʻqitildi, qolgan 540 tasi faqat tekshirish uchun chizilgan.
- Model: 64 → 64 → 2 → 64 → 64 avtoenkoder, 3 000 marta oʻqitildi. Javoblar (yorliqlar) oʻqitishda ishlatilmagan.
- 5 qo'shni ovoz bilan harf topish: avtoenkoder 79,1%, bosh komponentlar tahlili 59,6% (bu omborning `digitmap/train.py` bilan hisoblangan qiymat. Maʼlumotni bo'lish va boshlang'ich qiymatga qarab o'zgaradi).
- Nima qila olasiz: 0-oʻqitish → 3 000 gacha ijro, ranglarni oʻchirish, faqat xato nuqtalarni koʻrish, nuqtani bosib asl rasm bilan qayta chizilgan rasmni solishtirish, boʻsh joyni bosib oʻsha joydagi harfni tasavvur qilish, 8×8 katakka oʻzingiz yozib xaritaga qoʻyish.

## O'qishda bilish kerak

- Nuqtali yuzlar, lupa raqamlari, aniqlik va ehtimollar — sahifa ichida hisoblangan **tushuntirish modeli** qiymatlari. Haqiqiy yuz maʼlumoti emas.
- Bellashuv natijasi — "faqat markaziy yuzni o'rganib" olingan natija. Shartlarni o'zgartirgandagi natijalar ham bellashuv ostida yozilgan.
- 1-qismdagi mushuk, it va ko'cha rasmlari hamda masofa bo'yash taxtasi AI bilan yaratilgan (haqiqiy surat emas). Sahifaga joylashtirilgan va `img/` da nusxasi bor.
- Muqova va qism sarlavhasidagi o'yin ekrani kod bilan chizilgan (monitor ramkasi + qahramon ifodasi). Shu konsepsiyadagi piksel-art rasm ko'rsatmasi `docs/SCENES_game_screens.md` da. Robot faqat AbaBot.

## Fayllar

| Fayllar | Mazmun |
|---|---|
| `index.html` | 1-qism tushuntirish sahifasi (yagona fayl, tashqi kutubxona yo'q) |
| `part2.html` | 2-qism tushuntirish sahifasi (yagona fayl) |
| `digitmap/index.html` | 3D tajriba «Raqamlar xaritasi» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Tajriba maʼlumoti va uni qayta yaratadigan o'rganish skripti |
| `chars3d/lab3d.js` | 3D qahramon moduli |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Tasvir ishlab chiqarish spetsifikatsiyasi (1-qism · 2-qism) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Muqova rasmi ko'rsatmasi (1-qism · 2-qism) |
| `docs/SCENES_game_screens.md` | O'yin ekrani sahnalari rasm ko'rsatmalari (muqova 2 + qism sarlavhasi 9) |
| `cover_manifest.json` | Muqova, ontologiya va til holati (holat taxtasiga bog'lanish) |
| `KG_new_ids.json` | Seriya reestriga qo'shiladigan yangi tushuncha IDlari |

## Muallif va huquqlar

Matn · Ahn Sangsun (M-Robo kompaniyasi rahbari) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Qahramon nomlari, sozlamalari va rasmlari © Ahn Sangsun. Ruxsatsiz foydalanish mumkin emas.

---

<a id="ru"></a>

# Игра: угадай лицо — CNN в 20 главах

Пояснения AI-лаборатории · спецвыпуск про CNN · для не-специалистов

**Смотреть:** часть 1 https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html · часть 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.ru.html · 3D-карта цифр https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

За экраном стоит один из Ha-ru, Sia и Moa. Доктор, исследователь-дрозофила и АбаБот по очереди угадывают лицо. Пройдя 20 глав по порядку, вы разберёте десять основных идей CNN (сверточной нейронной сети, модели для распознавания изображений). Код и формулы знать не нужно — достаточно нажимать кнопки.

## Язык

Этот выпуск доступен на корейском (исходный) и ещё на шести языках.

- Как выбрать: в верхнем меню — список языков 🌐 или баннер 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, открывается версия на этом языке. Если открыт адрес переводной версии, она остаётся.
- Чтобы открыть сразу на языке, добавь к адресу `?lang=en` и т. п.
- Файлы языковых версий имеют вид `имя.код-языка.html`.

<!-- i18n:langtable -->
| Язык | Имя файла | Смотреть |
|---|---|---|
| 한국어 | `index.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Смотреть](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Состав

| Часть | глава | Содержание |
|---|---|---|
| Лицо — это таблица чисел | 1~2 | Точечное лицо 8×8, почему сравнение целиком ломается |
| Лупа Доктора | 3~8 | Свёртка, фильтры, размер выхода, паддинг, шаг, ReLU |
| Сводка исследователя-дрозофилы | 9~12 | Max и average pooling, устойчивость к сдвигу, каналы |
| Очередь передачи | 13~14 | Развёртка, полносвязный слой |
| Вероятности АбаБота | 15~17 | Softmax, функция потерь кросс-энтропии, градиентный спуск |
| Прогон одного раунда | 18~20 | Число параметров, полный поток, ограничения |

Также есть «Где применяется CNN» (классификация, детекция, сегментация, перенос обучения), поединок (учиться только на центральных лицах и угадывать сдвинутые), атлас (LeNet-5, AlexNet, VGG, ResNet), указатель знаний и пакет онтологии с библиографией.

## Часть 2 — игра «найди лицо» (главы 21–26)

| Часть | глава | Содержание |
|---|---|---|
| Поиск | 21~24 | Один вопрос на окно, сдвиг окна, перекрытие (IoU) и объединение рамок (NMS), попадания, пропуски и ложные срабатывания |
| Раскраска | 25 | Раскраска по классам и поштучная (семантическая и экземплярная сегментация) |
| Заимствование | 26 | Взять лупу из части 1 и выучить новых кандидатов (перенос обучения, извлечение признаков) |

В поединке вопрос такой: «сдвигать окно по одной клетке или перескакивать через три?»

## 3D-экспериментальная карта — карта цифр (`digitmap/`)

Часть 1 начинается с тезиса «распознать цифру и распознать лицо — почти одна задача»: и рукописная цифра, и лицо — это 64 числа на сетке 8×8. 3D-экспериментальная карта сжимает рукописные цифры до двух чисел и снова восстанавливает их — и можно посмотреть на результат.

- Данные: набор рукописных цифр UCI (8×8 клеток, 1 797 изображений). Обучение на 1 257, остальные 540 нарисованы на полу.
- Модель: автоэнкодер 64 → 64 → 2 → 64 → 64, обучение 3 000 раз. Метки (ответы) в обучении не используются.
- Классификация по 5 соседям: автоэнкодер 79.1%, метод главных компонент 59.6% (вычислено `digitmap/train.py` из этого репозитория; зависит от разбиения данных и начальных значений).
- Что можно сделать: обучение с 0 до 3 000 повторов, выключить цвет, смотреть только ошибки, нажать на точку и сравнить с исходником и перерисованным, нажать на пустой пол и представить, какая там буква, записать свои 8×8 клеток и отправить на карту.

## Что важно знать при чтении

- Точечные лица, цифры в лупах, точность и вероятности — значения **учебной модели**, посчитанные на этой странице. Это не реальные данные лиц.
- Результат поединка — то, что получилось, когда учились только на центральных лицах. Результаты при других условиях записаны под поединком.
- Картинки кошки, собаки и улицы из части 1 и цветная доска сегментации сделаны ИИ (не настоящие фото). Они встроены в страницу, копии лежат в `img/`.
- Игровые экраны на обложке и в заголовках частей нарисованы кодом (рамка монитора + выражения персонажей). Описание пиксель-арта для той же концепции — в `docs/SCENES_game_screens.md`. Роботов используется только АбаБот.

## Файлы

| Файлы | Содержание |
|---|---|
| `index.html` | Страница главы части 1 (один файл, внешних библиотек нет) |
| `part2.html` | Страница главы части 2 (один файл) |
| `digitmap/index.html` | 3D-экспериментальная «Карта цифр» (three.js) |
| `digitmap/data.js` · `digitmap/train.py` | Данные для эксперимента и скрипт обучения, которым они пересчитываются |
| `chars3d/lab3d.js` | Модуль 3D-персонажей |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Спецификация для создания изображений (части 1 и 2) |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Описание обложки (части 1 и 2) |
| `docs/SCENES_game_screens.md` | Набор описаний игровых сцен (обложка 2 + заголовки частей 9) |
| `cover_manifest.json` | Обложка, онтология и статус языков (связь со статусной таблицей) |
| `KG_new_ids.json` | Новый ID понятия для реестра серии |

## Автор и права

Текст — Ан Сансун (генеральный директор M-Robo) · https://adminmrobo.github.io/who_am_i/who_am_i.html

Имена, настройки и изображения персонажей © Ан Сансун. Без разрешения использовать нельзя.

---

<a id="vi"></a>

# Trò đoán khuôn mặt — học CNN qua 20 chương

Giải thích phòng thí nghiệm AI · Đặc biệt CNN · Cho người không chuyên

**Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Phía sau tấm chắn có một trong Haru, Sia, Moa đang đứng. Tiến sĩ, Nhà nghiên cứu Ruồi giấm và AbaBot nối tiếp nhau đoán khuôn mặt. Đi theo 20 chương theo thứ tự sẽ giải được mười công thức chính của CNN (mạng nơ-ron tích chập), mô hình nhận diện hình ảnh. Không cần biết code hay công thức, chỉ cần bấm nút là có thể theo dõi.

## **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.vi.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/

Loạt bài này có bản gốc tiếng Hàn và 6 bản ngoại ngữ.

- Ngôn ngữ
- Chuỗi bài này có bản gốc tiếng Hàn và sáu bản dịch ngoại ngữ.
- Thêm `?lang=en` vào cuối địa chỉ để mở ngay bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mã_ngôn_ngữ.html`.

<!-- i18n:langtable -->
| **Xem ngay:** Phần 1 https://adminmrobo.github.io/cnn_face_game_lab/ · Phần 2 https://adminmrobo.github.io/cnn_face_game_lab/part2.html · Bản đồ số 3D https://adminmrobo.github.io/cnn_face_game_lab/digitmap/ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/cnn_face_game_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Cấu trúc

| Phần | Chương | Nội dung |
|---|---|---|
| Phần | 1~2 | Chương |
| Khuôn mặt là bảng số | 3~8 | Ảnh chấm 8×8, vì sao so khớp cả khối bị hỏng |
| Kính lúp của Tiến sĩ | 9~12 | Tích chập, bộ lọc, kích thước đầu ra, padding, stride, ReLU |
| Tóm tắt của Ruồi giấm | 13~14 | Max·average pooling, chịu được dịch chuyển, kênh |
| Xếp hàng của người đưa tin | 15~17 | Trải phẳng, lớp kết nối đầy đủ |
| Xác suất của AbaBot | 18~20 | Softmax, hàm mất mát cross-entropy, gradient descent |

Một lượt chơi

## Phần 2 — Trò chơi tìm khuôn mặt (chương 21~26)

| Phần | Chương | Nội dung |
|---|---|---|
| Ngoài ra còn có "CNN dùng vào đâu" (phân loại·phát hiện·phân đoạn·học chuyển giao), Đối đầu (chỉ học khuôn mặt ở giữa rồi đoán khuôn mặt lệch một ô), bảng tra (LeNet-5·AlexNet·VGG·ResNet), Chỉ mục tri thức và gói ontology·thư mục. | 21~24 | Hỏi bằng một cửa sổ, trượt cửa sổ, tỷ lệ chồng lấp (IoU) và gộp hộp chồng lấp (NMS), đúng·bỏ sót·đoán nhầm |
| Tìm kiếm | 25 | Hỏi bằng một cửa sổ, trượt cửa sổ, IoU và dọn khung chồng (NMS), trúng·bỏ sót·đoán sai |
| Tô màu | 26 | Tô theo loại và tô từng cái (phân đoạn ngữ nghĩa · phân đoạn thể hiện) |

Mượn

## Bản thử nghiệm 3D — bản đồ số (`digitmap/`)

Phần 1 bắt đầu từ ý "nhận diện chữ và nhận diện khuôn mặt không khác nhau nhiều". Vì cả chữ số viết tay lẫn khuôn mặt đều là lưới 8×8, tức 64 số. Bản thử nghiệm 3D là màn hình cho xem kết quả khi nén chữ số viết tay đó xuống còn 2 số rồi vẽ lại.

- Dữ liệu: bộ chữ số viết tay UCI (lưới 8×8, 1.797 ảnh). Học trên 1.257 ảnh, vẽ 540 ảnh còn lại trên nền.
- Mô hình: autoencoder 64 → 64 → 2 → 64 → 64, học 3.000 lần. Không dùng nhãn (đáp án) khi học.
- Nhận diện chữ bằng biểu quyết 5 hàng xóm gần nhất: autoencoder 79,1%, PCA 59,6% (giá trị do `digitmap/train.py` trong kho này tính trực tiếp. Có thể thay đổi tùy cách chia dữ liệu và giá trị khởi đầu).
- Có thể làm: học từ 0 → phát lại đến 3.000, tắt màu, chỉ xem chỗ sai, chấm vào điểm để so ảnh gốc với ảnh vẽ lại, chạm vào nền trống để tưởng tượng chữ ở đó, viết trực tiếp vào lưới 8×8 rồi đưa lên bản đồ.

## Điều cần biết khi đọc

- Khuôn mặt chấm, kính lúp số, độ chính xác và xác suất đều là giá trị của **mô hình minh họa** tính ngay trên trang. Không phải dữ liệu khuôn mặt thật.
- Điều cần biết khi đọc
- Ảnh mèo, chó, khoảng cách và bảng tô màu khoảng cách trong phần 1 là ảnh tạo bằng AI (không phải ảnh chụp thật). Đã nhúng vào trang và có bản sao trong `img/`.
- Ảnh màn hình trò chơi trên bìa và đầu phần được vẽ bằng code (khung màn hình + biểu cảm nhân vật). Hướng dẫn vẽ pixel-art cùng concept nằm trong `docs/SCENES_game_screens.md`. Robot chỉ dùng AbaBot.

## Tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `part2.html` | Trang giải thích phần 1 (một tệp, không thư viện ngoài) |
| `digitmap/index.html` | Trang giải thích phần 2 (một tệp) |
| `digitmap/data.js` · `digitmap/train.py` | Bảng thí nghiệm 3D "Bản đồ số" (three.js) |
| `chars3d/lab3d.js` | Dữ liệu của bảng thí nghiệm và script học để tạo lại dữ liệu đó |
| `docs/IMG_cnn_face_game.md` · `docs/IMG_cnn_find_game.md` | Module nhân vật 3D |
| `docs/COVER_cnn_face_game.md` · `docs/COVER_cnn_find_game.md` | Đặc tả sản xuất hình ảnh (phần 1 · phần 2) |
| `docs/SCENES_game_screens.md` | Chỉ dẫn vẽ ảnh bìa (phần 1 · phần 2) |
| `cover_manifest.json` | Bộ chỉ dẫn vẽ cảnh màn hình game (bìa 2 + đầu phần 9) |
| `KG_new_ids.json` | Bảng bìa·ontology·tình trạng ngôn ngữ (liên kết bảng trạng thái) |

## ID khái niệm mới để thêm vào sổ đăng ký chuỗi bài

Tác giả và quyền

Tên nhân vật, thiết lập và hình vẽ © Ahn Sangsun. Không được sử dụng khi chưa có sự cho phép.
