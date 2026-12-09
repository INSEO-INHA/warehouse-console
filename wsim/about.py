"""콘솔 정보: 작성자 표기는 이 한 곳에서 관리한다 (사이드바 맨 아래와 'ⓘ 이 콘솔은?' 팝오버가 같이 씀)."""
AUTHOR_AFFILIATION = "물류전문대학원"
AUTHOR_NAME = "김인서"


def author_line() -> str:
    """한 줄 표기: '물류전문대학원 김인서'."""
    return f"{AUTHOR_AFFILIATION} {AUTHOR_NAME}"
