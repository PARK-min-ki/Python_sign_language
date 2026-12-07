# 손 안내 이미지 편집 기록

- 도구: 내장 `image_gen` (CLI/API 키 방식 아님)
- 원본: 사용자가 첨부한 `sign_reference.png`, 600×479, 7열×5행
- 결과: `sign_hands_rgba.png`, 1404×1120, RGBA PNG
- 코드에서는 손 알파에 0.55를 곱하고 자모를 검은색으로 별도 표시합니다.
- 원본 손 그림의 칸 순서에 따라 자모를 대응합니다. 모델 클래스 번호와 이미지 칸 번호를 혼용하지 않습니다.

사용한 최종 프롬프트:

> Use case: background-extraction. Edit the provided Korean fingerspelling sprite atlas for a learning game. Produce a PNG with REAL TRANSPARENT ALPHA background, not a checkerboard. Preserve the exact 7-column by 5-row grid, positions, aspect ratio and all 35 original hand illustrations pixel-faithfully. Keep every finger, thumb, gesture, hand orientation and black line detail unchanged; these are instructional gestures, not decorative art. Only remove the blue/green rounded tile backgrounds, white grid dividers, and all printed Korean letters at bottoms of cells. Preserve the peach skin fill and all outlines. Do not invent or redraw any hands. For each of the 35 equal grid cells, its original hand(s) must remain in the original relative location, and the label area at bottom must now be transparent. No text, no border, no shadow, no extra elements. Hands themselves should remain fully opaque in the PNG so game code can uniformly display them at 55% opacity later. Preserve original 600x479 canvas if possible, otherwise same exact aspect and grid coordinates.
