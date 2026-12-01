# 01. 사용 API

**확정 · 2026-12-01**

## 1. 현재 코드

현재 크레이트에는 스캐폴드의 설정 타입 `ViewportDesc`, `Extent2D`, `GraphicsBackend`, `Color`와 그 단위 테스트만 있습니다. 이 타입들은 아래 API로 교체할 자리입니다. `GraphicsBackend`의 `Metal`, `Vulkan`, `Dx12`, `WebGpu`는 네 어댑터에 대응합니다. `Cpu`는 없애는 것이 제안입니다([어댑터](03-adapters-and-pipeline.md) §4). [현재 API](../crates/opale/src/lib.rs)

## 2. 사용 순서 (확정, 2026-12-01)

DSL 없이 일반 Rust 값과 메서드로 조립합니다. 호출 순서와 각 단계가 보장하는 것이 계약입니다. 아래 코드의 이름은 구현 전에 적은 것이라, 구현하면서 달라지면 이 문서를 실제 API로 고칩니다.

```rust
// 1. 엔진: 어댑터를 고르고 GPU 디바이스를 연다.
let engine = opale::Engine::new(opale::AdapterRequest::default()).await?;

// 2. 장면 편집: 어느 스레드에서든 열고, 커밋하면 새 버전이 된다.
let scene = engine.scene(); // Send + Sync 핸들
let mut edit = scene.edit();
let mesh = edit.mesh(opale::Mesh { positions, normals, uvs, indices });
let paint = edit.material(opale::OpenPbr { base_color, metalness: 1.0, ..Default::default() });
edit.instances(mesh, paint, &transforms);
edit.light(opale::Light::area(quad, radiance));
let version = edit.commit();

// 3. 실시간 뷰: 호스트가 프레임을 요청할 때마다 최신 버전을 그리고 누적한다.
let view = engine.view(camera, extent);

// 4. 최종 렌더: 고정한 버전을 목표 샘플 수까지 점진적으로 그린다.
let job = engine.render(opale::RenderDesc { version, camera, extent, samples: 4096, aovs });
let progress = job.progress(); // 지금까지의 샘플 수와 미리보기
let image = job.finish().await?; // 선형 HDR 색과 요청한 AOV
```

- **편집**: `edit()`는 다른 스레드의 편집이나 진행 중인 렌더를 기다리지 않습니다. 커밋은 단조 증가하는 버전을 돌려줍니다. 두 편집이 동시에 커밋하면 커밋 순서대로 적용하고, 같은 항목을 바꿨다면 나중 커밋의 값이 남습니다.
- **실시간 뷰**: 정지 장면을 위해 별도 이벤트 루프를 돌리지 않습니다. 호스트가 프레임을 요청하면 그 시점의 최신 버전을 쓰고, 버전·카메라·크기가 그대로면 이전 프레임에 샘플을 더합니다. 크기의 한 축이 0이면 그리기를 쉬고, 복구되면 새 타깃에서 누적을 다시 시작합니다.
- **최종 렌더**: 시작할 때 받은 버전을 끝까지 씁니다. 그 뒤의 편집은 이 작업에 보이지 않습니다. 작업을 버리면 GPU 작업도 다음 묶음 경계에서 멈춥니다.
- **출력**: 최종 렌더의 결과는 CPU에서 읽을 수 있는 선형 `f32` RGBA 버퍼와 AOV입니다. 파일 형식(EXR 등)으로의 저장은 어댑터로 둡니다(미정).
- **오류**: 디바이스 상실, 메모리 부족, 어댑터가 요청한 기능을 지원하지 않는 경우는 패닉이 아니라 오류 값입니다.
