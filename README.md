# hyperish/opale

하이퍼리쉬(Hyperish) 프레임워크 패밀리의 **GPU 연산 기반 렌더링 엔진** 레포입니다. C4D급 렌더링과 실시간 동시성을 함께 챙기는 라이브러리를 목표로 하며, 어댑터는 Vulkan, D3D, Metal, WebGPU 네 가지를 지원 목표로 합니다.

아직 렌더러는 없습니다. 현재 크레이트는 스캐폴드의 설정 타입만 제공하며, 이 타입들은 [사용 API](docs/01-dx-and-dsl.md)의 엔진 API로 교체됩니다.

```rust
use opale::prelude::*;

let viewport = ViewportDesc::new(1920, 1080)
    .with_backend(GraphicsBackend::Metal)
    .with_clear_color(Color::rgba(0.05, 0.06, 0.08, 1.0));
```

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
