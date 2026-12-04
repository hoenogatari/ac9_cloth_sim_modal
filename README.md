# AC9 Cloth Sim

[English](README.en.md)

> **このフォークはクラウド GPU（Modal）を足したものです。** アドオンの NVIDIA 向けソルバーをそのまま、ご自分の
> [Modal](https://modal.com) のワークスペースで借りた GPU で動かします。NVIDIA GPU の無い Mac（Apple Silicon）や
> Linux でもシミュレーションできます。アドオンの設定で「計算する場所」を「クラウド GPU（Modal）」にし、Modal の
> トークンを貼り、GPU を選んで「接続」を押します。シミュレートはクラウドで（通常の Live の計算で）動き、料金はご自分の
> Modal アカウントに秒単位でかかります。布を引く操作（Ctrl+ドラッグ）は通信の分だけ少し遅れて効きます。精密（試験中）には、
> これまでどおり手元の NVIDIA GPU が要ります。
> それ以外は [openfashion-labs/ac9_cloth_sim](https://github.com/openfashion-labs/ac9_cloth_sim) のまま（GPL-3.0-or-later）です。

Blender の中で、2D の型紙と 3D の服を行き来しながら服を作るアドオンです。
型紙を描いて縫い合わせ、アバターに着せて、物理シミュレーションでシルエットやドレープを確かめます。
手持ちの型紙（BOM.xml・DXF）や、UV シーム付きのメッシュから始めることもできます。

**[説明書（日本語）](https://openfashion-labs.github.io/ac9_cloth_sim/ja/) · [User guide (English)](https://openfashion-labs.github.io/ac9_cloth_sim/)**

## 動作環境・開発状況

Windows 64ビット / Blender 5.2 / NVIDIA GeForce RTX 20・30・40・50シリーズ。
詳しい対応条件やGPUの確認範囲は、説明書をご覧ください。

現在はα版です。機能・操作は今後変わります。保存した.blendが次の版で開けない場合があります。

## インストール

**[インストールの手順（説明書）](https://openfashion-labs.github.io/ac9_cloth_sim/ja/installation/)** — [インストール用リンク](https://openfashion-labs.github.io/ac9_cloth_sim/ja/installation/)のボタンを Blender へドラッグ＆ドロップして入れます。初めての手順・物理エンジンの入れ方・ZIP から手動で入れる方法は、説明書にまとめています。

## 困ったとき

使い方とトラブル対処は説明書へ。不具合は[Issues](https://github.com/openfashion-labs/ac9_cloth_sim/issues)へご報告ください。

## ライセンス

アドオン本体は無料で、商用にも使えます。[GPL-3.0-or-later](LICENSE)。Copyright (C) 2026 OpenFashion。
Newtonの改変部分は[Apache-2.0](ac9_cloth_sim/solver/newton_patch/LICENSE)（[NOTICE](ac9_cloth_sim/solver/newton_patch/NOTICE)）。
第三者部品はそれぞれの条件に従います。[THIRD_PARTY_NOTICES.txt](ac9_cloth_sim/THIRD_PARTY_NOTICES.txt)をご覧ください。
付属アバターは[CC0 1.0](ac9_cloth_sim/avatar_LICENSE.txt)です。
