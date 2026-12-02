# hyperish/opale

하이퍼리쉬(Hyperish) 프레임워크 패밀리의 **GPU 연산 기반 렌더링 엔진** 레포입니다. C4D급 렌더링과 실시간 동시성을 함께 챙기는 라이브러리를 목표로 하며, 어댑터는 Vulkan, D3D, Metal, WebGPU 네 가지를 지원 목표로 합니다.

1단계가 구현되어 있습니다. 네 어댑터 중 하나를 WebGPU 기본 한도로 열고, 버전 단위로 편집한 장면을 wavefront 경로 추적기로 그립니다. 최종 렌더는 받은 버전을 끝까지 그리고, 실시간 뷰는 최신 버전을 따라가며 같은 경로 추적기를 프레임 사이에 누적합니다.

```rust
let engine = opale::Engine::new(opale::AdapterRequest::default()).await?;

// 장면은 어느 스레드에서든 편집하고, 커밋하면 새 버전이 됩니다.
let mut edit = engine.scene().edit();
let mesh = edit.mesh(opale::Mesh::new(positions, indices)?);
let paint = edit.material(opale::OpenPbr::default());
edit.instances(mesh, paint, &[opale::Transform::IDENTITY]);
edit.environment(opale::Environment::Uniform([1.0; 3]));
let version = edit.commit();

// 실시간 뷰는 프레임마다 최신 버전의 샘플을 하나 더합니다.
let mut view = engine.view(camera, extent);
view.frame().await?;

// 최종 렌더는 기다리는 동안 진행하고, 선형 HDR 이미지를 돌려줍니다.
let job = engine.render(opale::RenderDesc {
    version,
    camera,
    extent,
    samples: 4096,
    settings: opale::Settings::default(),
});
let image = job.finish().await?;
```

돌려 볼 수 있는 예제로 [바다 샘플](crates/opale/examples/ocean/README.md)이 있습니다. 풍속에 따른 파도를 시뮬레이션하고 경로 추적으로 그립니다. 터미널에서는 `cargo run --release -p opale --example ocean`으로 PNG 프레임을 만들고, 브라우저에서는 `python3 crates/opale/examples/ocean/run.py`로 실시간 뷰를 엽니다.

테스트는 네이티브 어댑터에서 `cargo test`, 브라우저의 WebGPU에서 `python3 crates/opale/tests/browser/run.py`로 돌립니다. CI는 같은 테스트를 Linux와 Windows(x86-64, arm64), macOS, iOS 시뮬레이터, Android 에뮬레이터, 헤드리스 Chrome에서 돌립니다. 실제 GPU와 실제 모바일 기기에서 확인하지 못한 범위는 [구현 계획](docs/05-implementation-plan.md)에 있습니다. 기준 이미지와 허용치의 근거는 [`crates/opale/tests/references`](crates/opale/tests/references/README.md)에 있습니다.

상위 범용 명세와 문서 상태 규칙(`확정` / `제안` / `미정`)은 [`hyperish/docs`](https://github.com/hyperish/docs)를 따릅니다.

| 문서 | 내용 |
|---|---|
| [제품 범위](docs/00-overview.md) | C4D급 렌더링과 실시간 동시성의 기준, 다른 주체와의 경계 |
| [사용 API](docs/01-dx-and-dsl.md) | 엔진·장면 편집·실시간 뷰·최종 렌더의 호출 순서 |
| [아키텍처](docs/02-architecture.md) | 계층, WebGPU 기준 경로, wavefront 경로 추적, 동시성 |
| [어댑터](docs/03-adapters-and-pipeline.md) | 네 어댑터의 계약과 구현 방식, 호스트 연결 |
| [결정 기록](docs/04-open-questions.md) | 열린 결정과 범위 변경 이력 |
| [구현 계획](docs/05-implementation-plan.md) | 구현 상태, 단계별 완료 기준 |

## 라이선스

Licensed under the [MIT License](LICENSE).

`Sequence::Sobol`이 쓰는 수열은 [`sobol_burley`](https://github.com/cessen/sobol_burley)(MIT)를 포크해 WGSL로 옮긴 것입니다. 그 크레이트와, 크레이트가 가져온 방향수(Joe와 Kuo)와 해시(hash-prospector)의 고지는 [`crates/opale/THIRD_PARTY_NOTICES.md`](crates/opale/THIRD_PARTY_NOTICES.md)에 있습니다.
